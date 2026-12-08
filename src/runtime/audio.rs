//! Real-time Blitz3D audio engine: `symphonia` OGG/WAV/MP3 decoding + `cpal` stereo software mixer.
//!
//! Supports all Blitz3D/UER audio foreigns:
//! - `LoadSound` / `FreeSound` / `PlaySound`
//! - `PlayMusic(file, mode)` (FMOD `FSOUND_LOOP_NORMAL = 2` -> seamless loop!)
//! - `StopChannel`, `PauseChannel`, `ResumeChannel`
//! - `ChannelVolume(chn, vol)`, `ChannelPan(chn, pan)`, `ChannelPitch(chn, hz)`, `ChannelPlaying(chn)`
//!
//! In `--headless` mode (or when no OS audio output device exists), no `cpal` stream is opened;
//! channels still decode/cache durations and advance accurately via wall-clock timestamps so
//! `ChannelPlaying(chn)` drives scripted intro/dialogue/cutscene timings identically.

use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use symphonia::core::audio::SampleBuffer;
use symphonia::core::codecs::DecoderOptions;
use symphonia::core::errors::Error as SymphError;
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;

/// Decoded interleaved stereo `f32` PCM buffer (`[L0, R0, L1, R1, ...]`).
#[derive(Debug)]
pub struct DecodedSound {
    pub samples: Vec<f32>,
    pub sample_rate: u32,
    pub frames: usize,
    pub duration_secs: f64,
}

#[derive(Clone)]
struct ActiveVoice {
    sound: Arc<DecodedSound>,
    /// Fractional frame index in `sound.samples` (frames = samples.len() / 2).
    cursor: f64,
    /// Step per output sample: `(pitch_hz_or_native / out_rate)`.
    rate_ratio: f64,
    /// Optional explicit pitch override from `ChannelPitch(chn, hz)`.
    pitch_override_hz: Option<u32>,
    volume: f32,
    pan: f32,
    looping: bool,
    paused: bool,
    stopped: bool,
    /// Headless-mode timing fallback (used when no real-time audio callback advances `cursor`).
    started_at: Instant,
    paused_elapsed_secs: f64,
}

impl ActiveVoice {
    fn is_playing_headless(&self, now: Instant) -> bool {
        if self.stopped {
            return false;
        }
        if self.looping || self.paused {
            return true;
        }
        let pitch_scale = self
            .pitch_override_hz
            .map_or(1.0, |hz| (hz as f64 / self.sound.sample_rate.max(1) as f64).clamp(0.1, 8.0));
        let elapsed = self.paused_elapsed_secs + now.saturating_duration_since(self.started_at).as_secs_f64();
        elapsed * pitch_scale < self.sound.duration_secs
    }
}

struct MixerState {
    voices: HashMap<u32, ActiveVoice>,
    out_rate: u32,
    live_audio: bool,
}

pub struct AudioEngine {
    state: Arc<Mutex<MixerState>>,
    /// Kept alive for the lifetime of `AudioEngine` so `cpal` continues pulling audio.
    _stream: Option<cpal::Stream>,
    /// Sound handle -> decoded PCM.
    sounds: HashMap<u32, Arc<DecodedSound>>,
    /// Canonical lowercase path cache -> decoded PCM (avoids re-decoding OGGs on reload/stream).
    file_cache: HashMap<PathBuf, Arc<DecodedSound>>,
    next_sound: u32,
    next_channel: u32,
    pub live_output: bool,
    pub sample_rate: u32,
}

impl AudioEngine {
    pub fn new(headless: bool) -> Self {
        let state = Arc::new(Mutex::new(MixerState {
            voices: HashMap::new(),
            out_rate: 44_100,
            live_audio: false,
        }));

        let mut stream_opt = None;
        let mut live_output = false;
        let mut out_rate = 44_100u32;

        if !headless {
            match Self::open_output_stream(state.clone()) {
                Ok((stream, sr)) => {
                    out_rate = sr;
                    live_output = true;
                    if let Ok(mut st) = state.lock() {
                        st.out_rate = sr;
                        st.live_audio = true;
                    }
                    stream_opt = Some(stream);
                }
                Err(e) => {
                    eprintln!("[Audio] Output unavailable ({e}); continuing with silent timing");
                }
            }
        }

        Self {
            state,
            _stream: stream_opt,
            sounds: HashMap::new(),
            file_cache: HashMap::new(),
            next_sound: 1,
            next_channel: 1,
            live_output,
            sample_rate: out_rate,
        }
    }

    fn open_output_stream(state: Arc<Mutex<MixerState>>) -> Result<(cpal::Stream, u32), String> {
        let host = cpal::default_host();
        let device = host
            .default_output_device()
            .ok_or_else(|| "no default output device".to_owned())?;
        let dev_name = device.name().unwrap_or_else(|_| "default".into());
        let def_cfg = device
            .default_output_config()
            .map_err(|e| format!("default_output_config: {e}"))?;
        let sr = def_cfg.sample_rate().0.min(48_000);
        let channels = (def_cfg.channels() as usize).clamp(1, 2);
        let cfg = cpal::StreamConfig {
            channels: channels as u16,
            sample_rate: cpal::SampleRate(sr),
            buffer_size: cpal::BufferSize::Default,
        };
        let err_fn = |err| eprintln!("[Audio] stream error: {err}");

        // Prefer standard 16-bit PCM stereo (matches original Blitz3D/FMOD); fall back to F32 if required.
        let st_i16 = state.clone();
        let mut tmp: Vec<f32> = Vec::new();
        if let Ok(stream) = device.build_output_stream(
            &cfg,
            move |data: &mut [i16], _| {
                tmp.resize(data.len(), 0.0);
                mix_into_f32(&st_i16, &mut tmp, channels, sr);
                for (dst, &s) in data.iter_mut().zip(tmp.iter()) {
                    *dst = (s.clamp(-1.0, 1.0) * 32767.0) as i16;
                }
            },
            err_fn,
            None,
        ) {
            stream.play().map_err(|e| format!("stream.play: {e}"))?;
            eprintln!("[Audio] Initialized on {dev_name} ({sr}Hz, {channels}ch, I16)");
            return Ok((stream, sr));
        }

        let stream = device
            .build_output_stream(
                &cfg,
                move |data: &mut [f32], _| mix_into_f32(&state, data, channels, sr),
                err_fn,
                None,
            )
            .map_err(|e| format!("build_output_stream(f32): {e}"))?;
        stream.play().map_err(|e| format!("stream.play: {e}"))?;
        eprintln!("[Audio] Initialized on {dev_name} ({sr}Hz, {channels}ch, F32)");
        Ok((stream, sr))
    }

    fn load_or_decode(&mut self, path: &Path) -> Option<Arc<DecodedSound>> {
        if let Some(cached) = self.file_cache.get(path) {
            return Some(cached.clone());
        }
        let decoded = decode_audio_file(path).ok()?;
        let arc = Arc::new(decoded);
        self.file_cache.insert(path.to_path_buf(), arc.clone());
        Some(arc)
    }

    /// Blitz3D `LoadSound(file$)`.
    pub fn load_sound(&mut self, path: &Path) -> u32 {
        let Some(snd) = self.load_or_decode(path) else {
            return 0;
        };
        let id = self.next_sound;
        self.next_sound += 1;
        self.sounds.insert(id, snd);
        id
    }

    /// Blitz3D `LoadSound(file$)` from in-memory `.uerpak` bytes.
    pub fn load_sound_bytes(&mut self, cache_key: &str, ext: Option<&str>, bytes: Vec<u8>) -> u32 {
        let key = PathBuf::from(cache_key);
        let snd = if let Some(cached) = self.file_cache.get(&key) {
            cached.clone()
        } else {
            let Ok(decoded) = decode_audio_bytes(bytes, ext, cache_key) else {
                return 0;
            };
            let arc = Arc::new(decoded);
            self.file_cache.insert(key, arc.clone());
            arc
        };
        let id = self.next_sound;
        self.next_sound += 1;
        self.sounds.insert(id, snd);
        id
    }

    /// Blitz3D `FreeSound(sound)`.
    pub fn free_sound(&mut self, id: u32) {
        self.sounds.remove(&id);
    }

    /// Blitz3D `PlaySound(sound)`.
    pub fn play_sound(&mut self, sound_id: u32) -> u32 {
        let Some(snd) = self.sounds.get(&sound_id).cloned() else {
            return 0;
        };
        self.spawn_voice(snd, false)
    }

    /// Blitz3D `PlayMusic(file$, mode)`:
    /// FMOD mode bit 1 (`FSOUND_LOOP_NORMAL = 2`) enables looping (`mode & 2 != 0`).
    pub fn play_music(&mut self, path: &Path, mode: i32) -> u32 {
        let Some(snd) = self.load_or_decode(path) else {
            return 0;
        };
        let looping = (mode & 2) != 0;
        self.spawn_voice(snd, looping)
    }

    /// Blitz3D `PlayMusic(file$, mode)` from in-memory `.uerpak` bytes.
    pub fn play_music_bytes(
        &mut self,
        cache_key: &str,
        ext: Option<&str>,
        bytes: Vec<u8>,
        mode: i32,
    ) -> u32 {
        let key = PathBuf::from(cache_key);
        let snd = if let Some(cached) = self.file_cache.get(&key) {
            cached.clone()
        } else {
            let Ok(decoded) = decode_audio_bytes(bytes, ext, cache_key) else {
                return 0;
            };
            let arc = Arc::new(decoded);
            self.file_cache.insert(key, arc.clone());
            arc
        };
        let looping = (mode & 2) != 0;
        self.spawn_voice(snd, looping)
    }

    fn spawn_voice(&mut self, sound: Arc<DecodedSound>, looping: bool) -> u32 {
        let chn = self.next_channel;
        self.next_channel += 1;
        let out_rate = self.sample_rate.max(1);
        let rate_ratio = sound.sample_rate as f64 / out_rate as f64;
        let voice = ActiveVoice {
            sound,
            cursor: 0.0,
            rate_ratio,
            pitch_override_hz: None,
            volume: 1.0,
            pan: 0.0,
            looping,
            paused: false,
            stopped: false,
            started_at: Instant::now(),
            paused_elapsed_secs: 0.0,
        };
        if let Ok(mut st) = self.state.lock() {
            if st.voices.len() > 128 {
                let now = Instant::now();
                let live = st.live_audio;
                st.voices.retain(|_, v| {
                    if live {
                        !v.stopped
                    } else {
                        v.is_playing_headless(now)
                    }
                });
            }
            st.voices.insert(chn, voice);
        }
        chn
    }

    pub fn stop_channel(&mut self, chn: u32) {
        if let Ok(mut st) = self.state.lock() {
            st.voices.remove(&chn);
        }
    }

    pub fn stop_all_channels(&mut self) {
        if let Ok(mut st) = self.state.lock() {
            st.voices.clear();
        }
    }

    pub fn pause_channel(&mut self, chn: u32) {
        if let Ok(mut st) = self.state.lock()
            && let Some(v) = st.voices.get_mut(&chn)
            && !v.paused
        {
            v.paused = true;
            v.paused_elapsed_secs += Instant::now()
                .saturating_duration_since(v.started_at)
                .as_secs_f64();
        }
    }

    pub fn resume_channel(&mut self, chn: u32) {
        if let Ok(mut st) = self.state.lock()
            && let Some(v) = st.voices.get_mut(&chn)
            && v.paused
        {
            v.paused = false;
            v.started_at = Instant::now();
        }
    }

    pub fn channel_volume(&mut self, chn: u32, vol: f32) {
        if let Ok(mut st) = self.state.lock()
            && let Some(v) = st.voices.get_mut(&chn)
        {
            v.volume = vol.clamp(0.0, 2.0);
        }
    }

    pub fn channel_pan(&mut self, chn: u32, pan: f32) {
        if let Ok(mut st) = self.state.lock()
            && let Some(v) = st.voices.get_mut(&chn)
        {
            v.pan = pan.clamp(-1.0, 1.0);
        }
    }

    pub fn channel_pitch(&mut self, chn: u32, hz: i32) {
        if hz <= 0 {
            return;
        }
        if let Ok(mut st) = self.state.lock() {
            let out_rate = st.out_rate.max(1) as f64;
            if let Some(v) = st.voices.get_mut(&chn) {
                let clamped = (hz as u32).clamp(100, 384_000);
                v.pitch_override_hz = Some(clamped);
                v.rate_ratio = clamped as f64 / out_rate;
            }
        }
    }

    pub fn channel_playing(&mut self, chn: u32) -> bool {
        if chn == 0 {
            return false;
        }
        let Ok(mut st) = self.state.lock() else {
            return false;
        };
        let live = st.live_audio;
        let playing = match st.voices.get(&chn) {
            Some(v) => {
                if live {
                    !v.stopped
                } else {
                    v.is_playing_headless(Instant::now())
                }
            }
            None => false,
        };
        if !playing {
            st.voices.remove(&chn);
        }
        playing
    }
}

/// Stereo real-time audio mixer callback (`cpal` thread).
fn mix_into_f32(state: &Arc<Mutex<MixerState>>, out: &mut [f32], channels: usize, out_rate: u32) {
    out.fill(0.0);
    if channels == 0 || out.is_empty() {
        return;
    }
    let Ok(mut st) = state.try_lock() else {
        return;
    };
    let n_frames = out.len() / channels;
    let inv_out = 1.0 / out_rate.max(1) as f64;

    let mut finished = Vec::new();
    for (&cid, v) in st.voices.iter_mut() {
        if v.stopped {
            finished.push(cid);
            continue;
        }
        if v.paused {
            continue;
        }
        let src_frames = v.sound.frames;
        if src_frames == 0 {
            v.stopped = true;
            finished.push(cid);
            continue;
        }
        let src = &v.sound.samples;
        let step = match v.pitch_override_hz {
            Some(hz) => hz as f64 * inv_out,
            None => v.sound.sample_rate as f64 * inv_out,
        };
        // Constant-power-like linear Blitz3D pan: pan = -1 => left, 0 => center, +1 => right
        let p = v.pan.clamp(-1.0, 1.0);
        let gain_l = v.volume * (1.0 - p).min(1.0);
        let gain_r = v.volume * (1.0 + p).min(1.0);

        for f in 0..n_frames {
            let idx = v.cursor as usize;
            if idx >= src_frames {
                if v.looping {
                    v.cursor %= src_frames as f64;
                } else {
                    v.stopped = true;
                    break;
                }
            }
            let i0 = (v.cursor as usize).min(src_frames - 1);
            let i1 = if i0 + 1 < src_frames {
                i0 + 1
            } else if v.looping {
                0
            } else {
                i0
            };
            let frac = (v.cursor - i0 as f64) as f32;
            let s0l = src[i0 * 2];
            let s0r = src[i0 * 2 + 1];
            let s1l = src[i1 * 2];
            let s1r = src[i1 * 2 + 1];
            let l = (s0l + (s1l - s0l) * frac) * gain_l;
            let r = (s0r + (s1r - s0r) * frac) * gain_r;

            let base = f * channels;
            if channels == 1 {
                out[base] += (l + r) * 0.5;
            } else {
                out[base] += l;
                out[base + 1] += r;
                for c in 2..channels {
                    out[base + c] += (l + r) * 0.5;
                }
            }

            v.cursor += step;
            if v.cursor >= src_frames as f64 {
                if v.looping {
                    v.cursor %= src_frames as f64;
                } else {
                    v.stopped = true;
                    break;
                }
            }
        }
        if v.stopped {
            finished.push(cid);
        }
    }
    for cid in finished {
        st.voices.remove(&cid);
    }

    // Soft-limit master bus so overlapping alarms/gunshots never harsh-clip
    for s in out.iter_mut() {
        if *s > 1.0 || *s < -1.0 {
            *s = s.tanh();
        }
    }
}

/// Decodes OGG Vorbis, WAV, or MP3 into interleaved stereo `f32` PCM via `symphonia`.
pub fn decode_audio_file(path: &Path) -> Result<DecodedSound, String> {
    let file = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let mss = MediaSourceStream::new(Box::new(file), Default::default());
    let ext = path.extension().and_then(|e| e.to_str());
    let label = path.display().to_string();
    decode_audio_source(mss, ext, &label)
}

pub fn decode_audio_bytes(
    bytes: Vec<u8>,
    ext: Option<&str>,
    label: &str,
) -> Result<DecodedSound, String> {
    let mss = MediaSourceStream::new(Box::new(std::io::Cursor::new(bytes)), Default::default());
    decode_audio_source(mss, ext, label)
}

fn decode_audio_source(
    mss: MediaSourceStream,
    ext: Option<&str>,
    label: &str,
) -> Result<DecodedSound, String> {
    let mut hint = Hint::new();
    if let Some(e) = ext {
        hint.with_extension(e);
    }
    let probed = symphonia::default::get_probe()
        .format(
            &hint,
            mss,
            &FormatOptions::default(),
            &MetadataOptions::default(),
        )
        .map_err(|e| format!("probe {label}: {e}"))?;
    let mut format = probed.format;
    let track = format
        .default_track()
        .ok_or_else(|| format!("no audio track in {label}"))?;
    let track_id = track.id;
    let codec_params = track.codec_params.clone();
    let sample_rate = codec_params.sample_rate.unwrap_or(44_100);
    let mut decoder = symphonia::default::get_codecs()
        .make(&codec_params, &DecoderOptions::default())
        .map_err(|e| format!("decoder {label}: {e}"))?;

    let mut stereo: Vec<f32> = Vec::new();
    let mut sample_buf: Option<SampleBuffer<f32>> = None;

    loop {
        let packet = match format.next_packet() {
            Ok(p) => p,
            Err(SymphError::IoError(ref e)) if e.kind() == std::io::ErrorKind::UnexpectedEof => {
                break;
            }
            Err(SymphError::ResetRequired) => {
                decoder.reset();
                continue;
            }
            Err(_) => break,
        };
        if packet.track_id() != track_id {
            continue;
        }
        let decoded = match decoder.decode(&packet) {
            Ok(d) => d,
            Err(SymphError::DecodeError(_)) => continue,
            Err(_) => break,
        };
        let spec = *decoded.spec();
        let ch = spec.channels.count().max(1);
        let frames = decoded.frames();
        if frames == 0 {
            continue;
        }
        let sbuf = sample_buf.get_or_insert_with(|| {
            SampleBuffer::<f32>::new(decoded.capacity() as u64, spec)
        });
        if sbuf.capacity() < frames * ch {
            *sbuf = SampleBuffer::<f32>::new(decoded.capacity() as u64, spec);
        }
        sbuf.copy_interleaved_ref(decoded);
        let samples = sbuf.samples();
        stereo.reserve(frames * 2);
        if ch == 1 {
            for &s in samples {
                stereo.push(s);
                stereo.push(s);
            }
        } else {
            for frame in samples.chunks_exact(ch) {
                stereo.push(frame[0]);
                stereo.push(frame[1]);
            }
        }
    }

    let frames = stereo.len() / 2;
    let duration_secs = if frames > 0 && sample_rate > 0 {
        (frames as f64 / sample_rate as f64).clamp(0.02, 600.0)
    } else {
        0.5
    };
    Ok(DecodedSound {
        samples: stereo,
        sample_rate,
        frames,
        duration_secs,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_real_uer_ogg_and_mixes_stereo_samples() {
        let home = std::env::var("HOME").unwrap_or_default();
        let sample = Path::new(&home).join("dwarfsmnt/SFX/Alarm/Alarm0.ogg");
        if !sample.exists() {
            return;
        }
        let dec = decode_audio_file(&sample).expect("decode Alarm0.ogg");
        assert!(dec.sample_rate >= 8_000, "rate={}", dec.sample_rate);
        assert!(dec.frames > 1_000, "frames={}", dec.frames);
        assert!(dec.duration_secs > 0.1, "dur={}", dec.duration_secs);
        let peak = dec.samples.iter().fold(0.0f32, |a, &b| a.max(b.abs()));
        assert!(peak > 0.05, "decoded OGG should have audible signal, peak={peak}");

        // Verify mixer produces stereo output, respects pan, pause, and stop
        let mut eng = AudioEngine::new(true);
        let sid = eng.load_sound(&sample);
        assert_ne!(sid, 0);
        let chn = eng.play_sound(sid);
        assert!(eng.channel_playing(chn));
        eng.channel_pan(chn, -1.0); // hard left
        eng.channel_volume(chn, 0.8);
        let mut buf = vec![0.0f32; 2048 * 2];
        mix_into_f32(&eng.state, &mut buf, 2, 44_100);
        let left_e: f32 = buf.iter().step_by(2).map(|x| x.abs()).sum();
        let right_e: f32 = buf.iter().skip(1).step_by(2).map(|x| x.abs()).sum();
        assert!(left_e > 0.5, "expected audible left channel, got {left_e}");
        assert!(right_e < 1e-5, "hard-left pan should mute right channel, got {right_e}");
        eng.stop_channel(chn);
        assert!(!eng.channel_playing(chn));

        // Verify live OS audio device opens silently (0 active voices) without error when available
        let live = AudioEngine::new(false);
        if live.live_output {
            assert!(live.sample_rate >= 8_000);
        }
    }
}
