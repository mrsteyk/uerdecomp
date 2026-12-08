//! Keyboard & mouse input state with Blitz3D DirectInput scancode mapping
//! plus deterministic frame-triggered inputs for headless testing.

use std::collections::VecDeque;

use winit::keyboard::KeyCode;

#[derive(Debug, Clone)]
pub enum HeadlessEvent {
    Click { frame: u64, x: u32, y: u32 },
    Key { frame: u64, scancode: u8, ascii: u8 },
}

pub struct InputState {
    pub keys_down: [bool; 256],
    pub keys_hit: [u32; 256],
    pub key_chars: VecDeque<u8>,
    /// Character/control event queue for Blitz3D `TextInput(txt$)` (`sub_10056200`: 8=BS, 127=Clear, >=32=Char).
    pub text_events: VecDeque<u32>,
    pub mouse_down: [bool; 4], // 1=L, 2=R, 3=M
    pub mouse_hit: [u32; 4],
    pub mouse_x: i32,
    pub mouse_y: i32,
    pub mouse_dx: i32,
    pub mouse_dy: i32,
    pub mouse_dz: i32,
    raw_dx_acc: f64,
    raw_dy_acc: f64,
    pub pointer_hidden: bool,
    pub focused: bool,
    pub close_requested: bool,
    scheduled: Vec<HeadlessEvent>,
    applied_frame: u64,
}

impl InputState {
    pub fn new(width: u32, height: u32, scheduled: Vec<HeadlessEvent>) -> Self {
        Self {
            keys_down: [false; 256],
            keys_hit: [0; 256],
            key_chars: VecDeque::new(),
            text_events: VecDeque::new(),
            mouse_down: [false; 4],
            mouse_hit: [0; 4],
            mouse_x: (width / 2) as i32,
            mouse_y: (height / 2) as i32,
            mouse_dx: 0,
            mouse_dy: 0,
            mouse_dz: 0,
            raw_dx_acc: 0.0,
            raw_dy_acc: 0.0,
            pointer_hidden: false,
            focused: true,
            close_requested: false,
            scheduled,
            applied_frame: u64::MAX,
        }
    }

    /// Applies any headless scripted clicks/keys scheduled for `frame`.
    pub fn begin_frame(&mut self, frame: u64) {
        if self.applied_frame == frame {
            return;
        }
        self.applied_frame = frame;
        if self.scheduled.is_empty() {
            return;
        }
        // Release previous frame's synthetic headless holds so clicks/keys act like clean taps.
        self.mouse_down[1] = false;
        self.keys_down.fill(false);

        let events = self.scheduled.clone();
        for ev in events {
            match ev {
                HeadlessEvent::Click { frame: f, x, y } if f == frame => {
                    self.mouse_dx = x as i32 - self.mouse_x;
                    self.mouse_dy = y as i32 - self.mouse_y;
                    self.mouse_x = x as i32;
                    self.mouse_y = y as i32;
                    self.mouse_down[1] = true;
                    self.mouse_hit[1] += 1;
                }
                HeadlessEvent::Key {
                    frame: f,
                    scancode,
                    ascii,
                } if f == frame => {
                    self.keys_down[scancode as usize] = true;
                    self.keys_hit[scancode as usize] += 1;
                    let ch = if ascii != 0 {
                        ascii
                    } else {
                        match scancode {
                            1 => 27,
                            28 => 13,
                            57 => b' ',
                            _ => 0,
                        }
                    };
                    if ch != 0 {
                        self.key_chars.push_back(ch);
                        if ch == 8 || ch == 127 || ch >= 32 {
                            self.text_events.push_back(ch as u32);
                        }
                    }
                }
                _ => {}
            }
        }
    }

    pub fn on_key(&mut self, code: KeyCode, pressed: bool, text: Option<&str>) {
        if let Some(sc) = keycode_to_blitz_scancode(code) {
            let idx = sc as usize;
            if pressed && !self.keys_down[idx] {
                self.keys_hit[idx] += 1;
            }
            self.keys_down[idx] = pressed;
            if pressed {
                if code == KeyCode::Backspace {
                    self.key_chars.push_back(8);
                    self.text_events.push_back(8);
                } else if code == KeyCode::Delete {
                    self.text_events.push_back(127);
                } else if let Some(t) = text {
                    for ch in t.chars() {
                        let cp = ch as u32;
                        if cp == 8 {
                            self.key_chars.push_back(8);
                            self.text_events.push_back(8);
                        } else if cp == 127 {
                            self.text_events.push_back(127);
                        } else if cp >= 32 {
                            if cp <= 255 {
                                self.key_chars.push_back(cp as u8);
                            }
                            self.text_events.push_back(cp);
                        }
                    }
                } else if sc == 1 {
                    self.key_chars.push_back(27);
                } else if sc == 28 {
                    self.key_chars.push_back(13);
                } else if sc == 57 {
                    self.key_chars.push_back(b' ');
                    self.text_events.push_back(b' ' as u32);
                }
            }
        }
    }

    /// Exact `TextInput(txt$)` semantics from `scp_cb_uer.exe` (`sub_10056200`):
    /// preserves `txt`, pops on BS (8), clears on DEL (127), appends chars >= 32.
    pub fn apply_text_input(&mut self, mut txt: String) -> String {
        while let Some(cp) = self.text_events.pop_front() {
            if cp == 8 {
                txt.pop();
            } else if cp == 127 {
                txt.clear();
            } else if cp >= 32
                && let Some(ch) = char::from_u32(cp)
            {
                txt.push(ch);
            }
        }
        txt
    }

    pub fn on_mouse_button(&mut self, btn: usize, pressed: bool) {
        if btn >= 1 && btn < self.mouse_down.len() {
            if pressed && !self.mouse_down[btn] {
                self.mouse_hit[btn] += 1;
            }
            self.mouse_down[btn] = pressed;
        }
    }

    pub fn on_mouse_move(&mut self, x: i32, y: i32) {
        self.mouse_dx += x - self.mouse_x;
        self.mouse_dy += y - self.mouse_y;
        self.mouse_x = x;
        self.mouse_y = y;
    }

    pub fn flush_keys(&mut self) {
        self.keys_hit.fill(0);
        self.key_chars.clear();
        self.text_events.clear();
    }

    pub fn on_raw_mouse_motion(&mut self, dx: f64, dy: f64) {
        if self.pointer_hidden && self.focused {
            self.raw_dx_acc += dx;
            self.raw_dy_acc += dy;
            let ix = self.raw_dx_acc.trunc() as i32;
            let iy = self.raw_dy_acc.trunc() as i32;
            if ix != 0 {
                self.raw_dx_acc -= ix as f64;
                self.mouse_dx += ix;
                self.mouse_x += ix;
            }
            if iy != 0 {
                self.raw_dy_acc -= iy as f64;
                self.mouse_dy += iy;
                self.mouse_y += iy;
            }
        }
    }

    pub fn move_mouse(&mut self, x: i32, y: i32) {
        self.mouse_x = x;
        self.mouse_y = y;
        self.mouse_dx = 0;
        self.mouse_dy = 0;
        self.raw_dx_acc = 0.0;
        self.raw_dy_acc = 0.0;
    }

    pub fn flush_mouse(&mut self) {
        self.mouse_hit.fill(0);
        self.mouse_dx = 0;
        self.mouse_dy = 0;
        self.mouse_dz = 0;
        self.raw_dx_acc = 0.0;
        self.raw_dy_acc = 0.0;
    }

    pub fn take_key_hit(&mut self, sc: i32) -> u32 {
        if (0..256).contains(&sc) {
            let v = self.keys_hit[sc as usize];
            self.keys_hit[sc as usize] = 0;
            v
        } else {
            0
        }
    }

    pub fn take_mouse_hit(&mut self, btn: i32) -> u32 {
        if (1..4).contains(&btn) {
            let v = self.mouse_hit[btn as usize];
            self.mouse_hit[btn as usize] = 0;
            v
        } else {
            0
        }
    }

    pub fn take_mouse_dx(&mut self) -> i32 {
        let v = self.mouse_dx;
        self.mouse_dx = 0;
        v
    }

    pub fn take_mouse_dy(&mut self) -> i32 {
        let v = self.mouse_dy;
        self.mouse_dy = 0;
        v
    }

    pub fn take_mouse_dz(&mut self) -> i32 {
        let v = self.mouse_dz;
        self.mouse_dz = 0;
        v
    }
}

/// Maps `winit::keyboard::KeyCode` to Blitz3D / DirectInput scancodes.
pub fn keycode_to_blitz_scancode(code: KeyCode) -> Option<u8> {
    let sc = match code {
        KeyCode::Escape => 1,
        KeyCode::Digit1 => 2,
        KeyCode::Digit2 => 3,
        KeyCode::Digit3 => 4,
        KeyCode::Digit4 => 5,
        KeyCode::Digit5 => 6,
        KeyCode::Digit6 => 7,
        KeyCode::Digit7 => 8,
        KeyCode::Digit8 => 9,
        KeyCode::Digit9 => 10,
        KeyCode::Digit0 => 11,
        KeyCode::Minus => 12,
        KeyCode::Equal => 13,
        KeyCode::Backspace => 14,
        KeyCode::Tab => 15,
        KeyCode::KeyQ => 16,
        KeyCode::KeyW => 17,
        KeyCode::KeyE => 18,
        KeyCode::KeyR => 19,
        KeyCode::KeyT => 20,
        KeyCode::KeyY => 21,
        KeyCode::KeyU => 22,
        KeyCode::KeyI => 23,
        KeyCode::KeyO => 24,
        KeyCode::KeyP => 25,
        KeyCode::BracketLeft => 26,
        KeyCode::BracketRight => 27,
        KeyCode::Enter => 28,
        KeyCode::ControlLeft => 29,
        KeyCode::KeyA => 30,
        KeyCode::KeyS => 31,
        KeyCode::KeyD => 32,
        KeyCode::KeyF => 33,
        KeyCode::KeyG => 34,
        KeyCode::KeyH => 35,
        KeyCode::KeyJ => 36,
        KeyCode::KeyK => 37,
        KeyCode::KeyL => 38,
        KeyCode::Semicolon => 39,
        KeyCode::Quote => 40,
        KeyCode::Backquote => 41,
        KeyCode::ShiftLeft => 42,
        KeyCode::Backslash => 43,
        KeyCode::KeyZ => 44,
        KeyCode::KeyX => 45,
        KeyCode::KeyC => 46,
        KeyCode::KeyV => 47,
        KeyCode::KeyB => 48,
        KeyCode::KeyN => 49,
        KeyCode::KeyM => 50,
        KeyCode::Comma => 51,
        KeyCode::Period => 52,
        KeyCode::Slash => 53,
        KeyCode::ShiftRight => 54,
        KeyCode::AltLeft => 56,
        KeyCode::Space => 57,
        KeyCode::F1 => 59,
        KeyCode::F2 => 60,
        KeyCode::F3 => 61,
        KeyCode::F4 => 62,
        KeyCode::F5 => 63,
        KeyCode::F6 => 64,
        KeyCode::F7 => 65,
        KeyCode::F8 => 66,
        KeyCode::F9 => 67,
        KeyCode::F10 => 68,
        KeyCode::F11 => 87,
        KeyCode::F12 => 88,
        KeyCode::ArrowUp => 200,
        KeyCode::ArrowLeft => 203,
        KeyCode::ArrowRight => 205,
        KeyCode::ArrowDown => 208,
        KeyCode::Delete => 211,
        _ => return None,
    };
    Some(sc)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_input_preserves_string_and_edits_chars() {
        let mut inp = InputState::new(1280, 720, Vec::new());
        // Idle frame must NOT erase existing textbox content
        assert_eq!(inp.apply_text_input("hello".into()), "hello");
        inp.on_key(KeyCode::KeyA, true, Some("a"));
        inp.on_key(KeyCode::KeyB, true, Some("b"));
        assert_eq!(inp.apply_text_input("seed_".into()), "seed_ab");
        inp.on_key(KeyCode::Backspace, true, Some("\x08"));
        assert_eq!(inp.apply_text_input("seed_ab".into()), "seed_a");
        inp.on_key(KeyCode::Delete, true, None);
        assert_eq!(inp.apply_text_input("seed_a".into()), "");
    }
}
