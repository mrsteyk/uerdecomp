//! Windowed Vulkan 1.4 presentation (`winit` + `VK_KHR_surface` + `VK_KHR_swapchain`).
//! Strictly opt-in: never instantiated when `--headless` is enabled.

use std::ffi::CStr;
use std::time::Duration;

use ash::vk;
use raw_window_handle::{HasDisplayHandle, HasWindowHandle, RawDisplayHandle, RawWindowHandle};
use winit::application::ApplicationHandler;
use winit::dpi::PhysicalSize;
use winit::event::{DeviceEvent, DeviceId, ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::keyboard::PhysicalKey;
use winit::platform::pump_events::EventLoopExtPumpEvents;
use winit::window::{CursorGrabMode, Window, WindowAttributes, WindowId};
use crate::runtime::input::InputState;

pub struct WindowHandleHolder {
    pub event_loop: EventLoop<()>,
    pub window: Window,
    pub required_instance_exts: Vec<&'static CStr>,
}

struct InitHandler {
    title: String,
    width: u32,
    height: u32,
    window: Option<Window>,
}

impl ApplicationHandler for InitHandler {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_none() {
            let attrs = WindowAttributes::default()
                .with_title(self.title.clone())
                .with_inner_size(PhysicalSize::new(self.width, self.height));
            self.window = event_loop.create_window(attrs).ok();
        }
    }

    fn window_event(&mut self, _: &ActiveEventLoop, _: WindowId, _: WindowEvent) {}
}

/// Computes an aspect-ratio-preserving centered destination rect `(x0, y0, x1, y1)`
/// for blitting a `(src_w, src_h)` game framebuffer into a `(dst_w, dst_h)` window/swapchain.
pub fn compute_letterbox_rect(src_w: u32, src_h: u32, dst_w: u32, dst_h: u32) -> (i32, i32, i32, i32) {
    if src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0 {
        return (0, 0, dst_w as i32, dst_h as i32);
    }
    let scale = (dst_w as f64 / src_w as f64).min(dst_h as f64 / src_h as f64);
    let fit_w = ((src_w as f64 * scale).round() as i32).clamp(1, dst_w as i32);
    let fit_h = ((src_h as f64 * scale).round() as i32).clamp(1, dst_h as i32);
    let ox = (dst_w as i32 - fit_w) / 2;
    let oy = (dst_h as i32 - fit_h) / 2;
    (ox, oy, ox + fit_w, oy + fit_h)
}

/// Maps physical window cursor coordinates `(wx, wy)` through the inverse of
/// `compute_letterbox_rect` into logical Blitz3D framebuffer pixels `[0..game_w, 0..game_h]`.
pub fn map_window_cursor_to_game(
    wx: f64,
    wy: f64,
    game_w: u32,
    game_h: u32,
    win_w: u32,
    win_h: u32,
) -> (i32, i32) {
    let (x0, y0, x1, y1) = compute_letterbox_rect(game_w, game_h, win_w, win_h);
    let fw = (x1 - x0).max(1) as f64;
    let fh = (y1 - y0).max(1) as f64;
    let gx = ((wx - x0 as f64) * (game_w as f64 / fw)).floor() as i32;
    let gy = ((wy - y0 as f64) * (game_h as f64 / fh)).floor() as i32;
    (
        gx.clamp(0, game_w.saturating_sub(1) as i32),
        gy.clamp(0, game_h.saturating_sub(1) as i32),
    )
}

struct PumpHandler<'a> {
    input: &'a mut InputState,
    game_size: (u32, u32),
    window_size: &'a mut (u32, u32),
    needs_recreate: &'a mut bool,
}

impl ApplicationHandler for PumpHandler<'_> {
    fn resumed(&mut self, _: &ActiveEventLoop) {}

    fn window_event(&mut self, _: &ActiveEventLoop, _: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => {
                self.input.close_requested = true;
            }
            WindowEvent::Focused(focused) => {
                self.input.focused = focused;
            }
            WindowEvent::Resized(size) => {
                *self.window_size = (size.width, size.height);
                *self.needs_recreate = true;
            }
            WindowEvent::ScaleFactorChanged { .. } => {
                *self.needs_recreate = true;
            }
            WindowEvent::KeyboardInput { event, .. } => {
                if let PhysicalKey::Code(code) = event.physical_key {
                    let pressed = event.state == ElementState::Pressed;
                    self.input
                        .on_key(code, pressed, event.text.as_deref());
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                // When pointer is hidden/captured for FPS mouselook, raw DeviceEvent::MouseMotion drives movement.
                if !(self.input.pointer_hidden && self.input.focused) {
                    let (gx, gy) = map_window_cursor_to_game(
                        position.x,
                        position.y,
                        self.game_size.0,
                        self.game_size.1,
                        self.window_size.0,
                        self.window_size.1,
                    );
                    self.input.on_mouse_move(gx, gy);
                }
            }
            WindowEvent::MouseInput { state, button, .. } => {
                let idx = match button {
                    MouseButton::Left => 1,
                    MouseButton::Right => 2,
                    MouseButton::Middle => 3,
                    _ => 0,
                };
                if idx != 0 {
                    self.input
                        .on_mouse_button(idx, state == ElementState::Pressed);
                }
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let dz = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y.round() as i32,
                    MouseScrollDelta::PixelDelta(p) => (p.y / 32.0).round() as i32,
                };
                self.input.mouse_dz += dz;
            }
            _ => {}
        }
    }

    fn device_event(&mut self, _: &ActiveEventLoop, _: DeviceId, event: DeviceEvent) {
        if let DeviceEvent::MouseMotion { delta: (dx, dy) } = event {
            self.input.on_raw_mouse_motion(dx, dy);
        }
    }
}

impl WindowHandleHolder {
    pub fn create(title: &str, width: u32, height: u32) -> Result<Self, String> {
        let mut event_loop = EventLoop::new().map_err(|e| format!("EventLoop::new: {e}"))?;
        let mut init = InitHandler {
            title: title.to_owned(),
            width,
            height,
            window: None,
        };
        let _ = event_loop.pump_app_events(Some(Duration::from_millis(50)), &mut init);
        // Pump one extra tick so Wayland/X11 compositors deliver initial output/monitor globals.
        let _ = event_loop.pump_app_events(Some(Duration::from_millis(16)), &mut init);
        let window = init
            .window
            .ok_or("failed to create winit window (no display?)")?;
        let disp = window
            .display_handle()
            .map_err(|e| format!("display_handle: {e}"))?;
        let mut exts: Vec<&'static CStr> = vec![ash::khr::surface::NAME];
        match disp.as_raw() {
            RawDisplayHandle::Wayland(_) => exts.push(ash::khr::wayland_surface::NAME),
            RawDisplayHandle::Xlib(_) => exts.push(ash::khr::xlib_surface::NAME),
            RawDisplayHandle::Xcb(_) => exts.push(ash::khr::xcb_surface::NAME),
            RawDisplayHandle::Windows(_) => exts.push(ash::khr::win32_surface::NAME),
            other => return Err(format!("unsupported window display handle: {other:?}")),
        }
        Ok(Self {
            event_loop,
            window,
            required_instance_exts: exts,
        })
    }

    pub unsafe fn create_vk_surface(
        &self,
        entry: &ash::Entry,
        instance: &ash::Instance,
    ) -> Result<vk::SurfaceKHR, String> {
        let disp = self
            .window
            .display_handle()
            .map_err(|e| format!("display_handle: {e}"))?;
        let win = self
            .window
            .window_handle()
            .map_err(|e| format!("window_handle: {e}"))?;
        match (disp.as_raw(), win.as_raw()) {
            (RawDisplayHandle::Wayland(d), RawWindowHandle::Wayland(w)) => {
                let loader = ash::khr::wayland_surface::Instance::new(entry, instance);
                let ci = vk::WaylandSurfaceCreateInfoKHR::default()
                    .display(d.display.as_ptr())
                    .surface(w.surface.as_ptr());
                unsafe { loader.create_wayland_surface(&ci, None) }
                    .map_err(|e| format!("create_wayland_surface: {e}"))
            }
            (RawDisplayHandle::Xlib(d), RawWindowHandle::Xlib(w)) => {
                let loader = ash::khr::xlib_surface::Instance::new(entry, instance);
                let ci = vk::XlibSurfaceCreateInfoKHR::default()
                    .dpy(
                        d.display
                            .map(|p| p.as_ptr().cast())
                            .unwrap_or(std::ptr::null_mut()),
                    )
                    .window(w.window);
                unsafe { loader.create_xlib_surface(&ci, None) }
                    .map_err(|e| format!("create_xlib_surface: {e}"))
            }
            (RawDisplayHandle::Xcb(d), RawWindowHandle::Xcb(w)) => {
                let loader = ash::khr::xcb_surface::Instance::new(entry, instance);
                let ci = vk::XcbSurfaceCreateInfoKHR::default()
                    .connection(
                        d.connection
                            .map(|p| p.as_ptr())
                            .unwrap_or(std::ptr::null_mut()),
                    )
                    .window(w.window.get());
                unsafe { loader.create_xcb_surface(&ci, None) }
                    .map_err(|e| format!("create_xcb_surface: {e}"))
            }
            (RawDisplayHandle::Windows(_), RawWindowHandle::Win32(w)) => {
                let loader = ash::khr::win32_surface::Instance::new(entry, instance);
                let ci = vk::Win32SurfaceCreateInfoKHR::default()
                    .hinstance(w.hinstance.map_or(0, |h| h.get()))
                    .hwnd(w.hwnd.get());
                unsafe { loader.create_win32_surface(&ci, None) }
                    .map_err(|e| format!("create_win32_surface: {e}"))
            }
            (d, w) => Err(format!("mismatched raw handles: {d:?} / {w:?}")),
        }
    }
}

pub struct SwapchainPresenter {
    pub holder: WindowHandleHolder,
    pub physical_device: vk::PhysicalDevice,
    pub surface_loader: ash::khr::surface::Instance,
    pub surface: vk::SurfaceKHR,
    pub swapchain_loader: ash::khr::swapchain::Device,
    pub swapchain: vk::SwapchainKHR,
    pub format: vk::Format,
    pub color_space: vk::ColorSpaceKHR,
    pub images: Vec<vk::Image>,
    pub extent: vk::Extent2D,
    pub window_size: (u32, u32),
    pub needs_recreate: bool,
    pub cursor_grabbed: bool,
    pub sem_acquire: [vk::Semaphore; 2],
    pub sem_present: Vec<vk::Semaphore>,
}

impl SwapchainPresenter {
    pub unsafe fn new(
        holder: WindowHandleHolder,
        entry: &ash::Entry,
        instance: &ash::Instance,
        physical_device: vk::PhysicalDevice,
        device: &ash::Device,
        width: u32,
        height: u32,
    ) -> Result<Self, String> {
        let surface_loader = ash::khr::surface::Instance::new(entry, instance);
        let surface = unsafe { holder.create_vk_surface(entry, instance) }?;
        let formats = unsafe {
            surface_loader.get_physical_device_surface_formats(physical_device, surface)
        }
        .map_err(|e| format!("surface_formats: {e}"))?;
        let fmt = formats
            .iter()
            .copied()
            .find(|f| f.format == vk::Format::B8G8R8A8_UNORM || f.format == vk::Format::R8G8B8A8_UNORM)
            .or_else(|| formats.first().copied())
            .ok_or("no surface formats")?;

        let swapchain_loader = ash::khr::swapchain::Device::new(instance, device);
        let init_size = holder.window.inner_size();
        let req_w = if init_size.width > 0 { init_size.width } else { width };
        let req_h = if init_size.height > 0 { init_size.height } else { height };
        let (swapchain, images, extent) = unsafe {
            Self::create_swapchain_inner(
                &surface_loader,
                &swapchain_loader,
                physical_device,
                surface,
                fmt.format,
                fmt.color_space,
                req_w,
                req_h,
                vk::SwapchainKHR::null(),
            )?
        };
        let sem_acquire = [
            unsafe { device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None) }
                .map_err(|e| format!("create_semaphore: {e}"))?,
            unsafe { device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None) }
                .map_err(|e| format!("create_semaphore: {e}"))?,
        ];
        let sem_present = Self::create_sem_vec(device, images.len())?;

        Ok(Self {
            holder,
            physical_device,
            surface_loader,
            surface,
            swapchain_loader,
            swapchain,
            format: fmt.format,
            color_space: fmt.color_space,
            images,
            extent,
            window_size: (extent.width, extent.height),
            needs_recreate: false,
            cursor_grabbed: false,
            sem_acquire,
            sem_present,
        })
    }

    fn create_sem_vec(device: &ash::Device, count: usize) -> Result<Vec<vk::Semaphore>, String> {
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            let s = unsafe { device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None) }
                .map_err(|e| format!("create_semaphore: {e}"))?;
            out.push(s);
        }
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn create_swapchain_inner(
        surface_loader: &ash::khr::surface::Instance,
        swapchain_loader: &ash::khr::swapchain::Device,
        physical_device: vk::PhysicalDevice,
        surface: vk::SurfaceKHR,
        format: vk::Format,
        color_space: vk::ColorSpaceKHR,
        fallback_w: u32,
        fallback_h: u32,
        old_swapchain: vk::SwapchainKHR,
    ) -> Result<(vk::SwapchainKHR, Vec<vk::Image>, vk::Extent2D), String> {
        let caps = unsafe {
            surface_loader.get_physical_device_surface_capabilities(physical_device, surface)
        }
        .map_err(|e| format!("surface_caps: {e}"))?;
        let extent = if caps.current_extent.width != u32::MAX {
            caps.current_extent
        } else {
            vk::Extent2D {
                width: fallback_w.clamp(caps.min_image_extent.width, caps.max_image_extent.width),
                height: fallback_h.clamp(caps.min_image_extent.height, caps.max_image_extent.height),
            }
        };
        if extent.width == 0 || extent.height == 0 {
            return Ok((vk::SwapchainKHR::null(), Vec::new(), extent));
        }
        let img_count = (caps.min_image_count + 1).min(if caps.max_image_count == 0 {
            3
        } else {
            caps.max_image_count
        });
        let modes = unsafe {
            surface_loader.get_physical_device_surface_present_modes(physical_device, surface)
        }
        .unwrap_or_default();
        let present_mode = if modes.contains(&vk::PresentModeKHR::MAILBOX) {
            vk::PresentModeKHR::MAILBOX
        } else {
            vk::PresentModeKHR::FIFO
        };
        let sci = vk::SwapchainCreateInfoKHR::default()
            .surface(surface)
            .min_image_count(img_count)
            .image_format(format)
            .image_color_space(color_space)
            .image_extent(extent)
            .image_array_layers(1)
            .image_usage(vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::COLOR_ATTACHMENT)
            .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
            .pre_transform(caps.current_transform)
            .composite_alpha(vk::CompositeAlphaFlagsKHR::OPAQUE)
            .present_mode(present_mode)
            .clipped(true)
            .old_swapchain(old_swapchain);
        let swapchain = unsafe { swapchain_loader.create_swapchain(&sci, None) }
            .map_err(|e| format!("create_swapchain: {e}"))?;
        let images = unsafe { swapchain_loader.get_swapchain_images(swapchain) }
            .map_err(|e| format!("get_swapchain_images: {e}"))?;
        Ok((swapchain, images, extent))
    }

    /// Safely recreates the swapchain after a tiling WM resize or `OUT_OF_DATE` / `SUBOPTIMAL`.
    /// Returns `Ok(false)` if the window is currently zero-sized (minimized / hidden workspace).
    pub fn recreate(&mut self, device: &ash::Device) -> Result<bool, String> {
        let inner = self.holder.window.inner_size();
        let req_w = if inner.width > 0 { inner.width } else { self.window_size.0 };
        let req_h = if inner.height > 0 { inner.height } else { self.window_size.1 };
        if req_w == 0 || req_h == 0 {
            self.needs_recreate = true;
            return Ok(false);
        }
        unsafe {
            let _ = device.device_wait_idle();
        }
        let old = self.swapchain;
        let (new_sc, new_imgs, new_ext) = unsafe {
            Self::create_swapchain_inner(
                &self.surface_loader,
                &self.swapchain_loader,
                self.physical_device,
                self.surface,
                self.format,
                self.color_space,
                req_w,
                req_h,
                old,
            )?
        };
        if new_ext.width == 0 || new_ext.height == 0 || new_sc == vk::SwapchainKHR::null() {
            self.needs_recreate = true;
            return Ok(false);
        }
        unsafe {
            if old != vk::SwapchainKHR::null() {
                self.swapchain_loader.destroy_swapchain(old, None);
            }
            for s in self.sem_present.drain(..) {
                device.destroy_semaphore(s, None);
            }
            for s in &mut self.sem_acquire {
                device.destroy_semaphore(*s, None);
                *s = device
                    .create_semaphore(&vk::SemaphoreCreateInfo::default(), None)
                    .map_err(|e| format!("create_semaphore: {e}"))?;
            }
        }
        self.sem_present = Self::create_sem_vec(device, new_imgs.len())?;
        self.swapchain = new_sc;
        self.images = new_imgs;
        self.extent = new_ext;
        self.window_size = (new_ext.width, new_ext.height);
        self.needs_recreate = false;
        Ok(true)
    }

    pub fn pump_events(&mut self, input: &mut InputState, game_size: (u32, u32)) {
        let mut handler = PumpHandler {
            input,
            game_size,
            window_size: &mut self.window_size,
            needs_recreate: &mut self.needs_recreate,
        };
        let _ = self
            .holder
            .event_loop
            .pump_app_events(Some(Duration::ZERO), &mut handler);
        let want_grab = input.pointer_hidden && input.focused;
        if want_grab != self.cursor_grabbed {
            self.holder.window.set_cursor_visible(!want_grab);
            if want_grab {
                let _ = self
                    .holder
                    .window
                    .set_cursor_grab(CursorGrabMode::Locked)
                    .or_else(|_| self.holder.window.set_cursor_grab(CursorGrabMode::Confined));
            } else {
                let _ = self.holder.window.set_cursor_grab(CursorGrabMode::None);
            }
            self.cursor_grabbed = want_grab;
        }
    }

    pub fn set_title(&self, title: &str) {
        self.holder.window.set_title(title);
    }

    pub fn display_modes(&self, fallback: (u32, u32)) -> ((u32, u32), Vec<(u32, u32)>) {
        query_display_modes(Some(&self.holder.window), fallback)
    }

    pub unsafe fn destroy(&mut self, device: &ash::Device) {
        unsafe {
            for s in self.sem_acquire {
                device.destroy_semaphore(s, None);
            }
            for s in self.sem_present.drain(..) {
                device.destroy_semaphore(s, None);
            }
            if self.swapchain != vk::SwapchainKHR::null() {
                self.swapchain_loader
                    .destroy_swapchain(self.swapchain, None);
            }
            self.surface_loader.destroy_surface(self.surface, None);
        }
    }
}

/// Queries real monitor dimensions and supported 3D resolutions (or a rich standard list in headless mode).
pub fn query_display_modes(
    window: Option<&Window>,
    fallback: (u32, u32),
) -> ((u32, u32), Vec<(u32, u32)>) {
    let mut desktop = (fallback.0.max(1920), fallback.1.max(1080));
    let mut modes: Vec<(u32, u32)> = Vec::new();

    if let Some(win) = window {
        let primary = win
            .current_monitor()
            .or_else(|| win.primary_monitor())
            .or_else(|| {
                win.available_monitors()
                    .max_by_key(|m| m.size().width as u64 * m.size().height as u64)
            });
        if let Some(mon) = primary {
            let sz = mon.size();
            if sz.width >= 640 && sz.height >= 480 {
                desktop = (sz.width, sz.height);
            }
        }
        // Collect video modes across all connected monitors so Wayland/multi-head systems
        // never collapse to only a single fallback mode.
        for mon in win.available_monitors() {
            let sz = mon.size();
            if sz.width >= 640 && sz.height >= 480 && sz.width <= desktop.0 && sz.height <= desktop.1 {
                modes.push((sz.width, sz.height));
            }
            for vm in mon.video_modes() {
                let s = vm.size();
                if s.width >= 640 && s.height >= 480 && s.width <= desktop.0 && s.height <= desktop.1 {
                    modes.push((s.width, s.height));
                }
            }
        }
    }

    const STANDARD: &[(u32, u32)] = &[
        (640, 480),
        (800, 600),
        (1024, 768),
        (1280, 720),
        (1280, 800),
        (1366, 768),
        (1440, 900),
        (1600, 900),
        (1680, 1050),
        (1920, 1080),
        (1920, 1200),
        (2560, 1080),
        (2560, 1440),
        (3440, 1440),
        (3840, 2160),
    ];
    for &(w, h) in STANDARD {
        if w <= desktop.0 && h <= desktop.1 {
            modes.push((w, h));
        }
    }
    modes.push(desktop);
    modes.sort_unstable();
    modes.dedup();
    (desktop, modes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn letterbox_preserves_aspect_and_inverse_cursor() {
        // 4:3 launcher (640x480) inside ultrawide tiling pane (1920x1080) -> pillarboxed
        let (x0, y0, x1, y1) = compute_letterbox_rect(640, 480, 1920, 1080);
        assert_eq!((x0, y0, x1, y1), (240, 0, 1680, 1080));
        // Center of pane maps to center of 640x480
        assert_eq!(map_window_cursor_to_game(960.0, 540.0, 640, 480, 1920, 1080), (320, 240));
        // Top-left of active letterbox maps to (0, 0)
        assert_eq!(map_window_cursor_to_game(240.0, 0.0, 640, 480, 1920, 1080), (0, 0));

        // 16:9 game (1280x720) inside tall vertical tiling pane (960x1080) -> letterboxed
        let (x0, y0, x1, y1) = compute_letterbox_rect(1280, 720, 960, 1080);
        assert_eq!((x0, y0, x1, y1), (0, 270, 960, 810));
        assert_eq!(map_window_cursor_to_game(480.0, 540.0, 1280, 720, 960, 1080), (640, 360));
    }

    #[test]
    fn query_display_modes_includes_standard_resolutions() {
        let (desktop, modes) = query_display_modes(None, (1920, 1080));
        assert_eq!(desktop, (1920, 1080));
        assert!(modes.contains(&(1280, 720)));
        assert!(modes.contains(&(1600, 900)));
        assert!(modes.contains(&(1920, 1080)));
        assert!(modes.len() >= 8);
    }
}
