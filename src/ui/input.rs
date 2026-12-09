use gpui::{
    Bounds, DispatchPhase, Keystroke, Modifiers, MouseButton, MouseDownEvent, MouseMoveEvent,
    MouseUpEvent, Pixels, Point, ScrollDelta, ScrollWheelEvent, Window,
};
use render_lab::render::{Camera, CameraControl, CameraInput};
use std::{cell::Cell, rc::Rc};

const KEYS: [&str; 12] = [
    "w", "s", "a", "d", "e", "q", "space", "i", "k", "j", "l", "v",
];

#[derive(Default)]
pub(super) struct Navigation {
    held: Cell<u16>,
    modifiers: Cell<Modifiers>,
    jump_pressed: Cell<bool>,
    vault_pressed: Cell<bool>,
    drag_button: Cell<Option<MouseButton>>,
    pointer: Cell<Option<Point<Pixels>>>,
    drag_delta: Cell<[f32; 2]>,
    pan_delta: Cell<[f32; 2]>,
    scroll: Cell<f32>,
}

impl Navigation {
    pub fn key(&self, key: &Keystroke, pressed: bool) {
        self.modifiers.set(key.modifiers);
        let Some(index) = KEYS.iter().position(|&name| name == key.key) else {
            return;
        };
        let flag = 1u16 << index;
        let was_down = (self.held.get() & flag) != 0;
        let held = self.held.get() & !flag;
        let chord = key.modifiers.alt || key.modifiers.platform;
        let next_down = pressed && !chord;
        if next_down && !was_down {
            if index == 6 {
                self.jump_pressed.set(true);
            } else if index == 11 {
                self.vault_pressed.set(true);
            }
        }
        self.held.set(if next_down { held | flag } else { held });
    }

    pub fn set_modifiers(&self, modifiers: Modifiers) {
        self.modifiers.set(modifiers);
    }

    fn down(&self, index: usize) -> i8 {
        i8::from((self.held.get() & (1u16 << index)) != 0)
    }

    pub fn motion_keys(&self, include_wasd: bool) -> [i8; 2] {
        let mut side = self.down(10) - self.down(9);
        let mut forward = self.down(7) - self.down(8);
        if include_wasd {
            side = (side + self.down(3) - self.down(2)).clamp(-1, 1);
            forward = (forward + self.down(0) - self.down(1)).clamp(-1, 1);
        }
        [side, forward]
    }

    pub fn take_jump_pressed(&self) -> bool {
        self.jump_pressed.replace(false)
    }

    pub fn take_vault_pressed(&self) -> bool {
        self.vault_pressed.replace(false)
    }

    pub fn sprint_down(&self) -> bool {
        self.modifiers.get().shift
    }

    pub fn clear(&self) {
        self.held.set(0);
        self.jump_pressed.set(false);
        self.vault_pressed.set(false);
        self.drag_button.set(None);
        self.pointer.set(None);
        self.drag_delta.set([0.; 2]);
        self.pan_delta.set([0.; 2]);
        self.scroll.set(0.);
    }

    pub fn take_input(&self, suppress_character_keys: bool) -> CameraInput {
        let (side, vertical, forward) = if suppress_character_keys {
            (0.0, f32::from(self.down(4) - self.down(5)), 0.0)
        } else {
            let side = f32::from(self.down(3) - self.down(2));
            let up = i8::from(self.down(4) != 0 || self.down(6) != 0);
            let vertical = f32::from(up - self.down(5));
            let forward = f32::from(self.down(0) - self.down(1));
            (side, vertical, forward)
        };
        let mods = self.modifiers.get();
        CameraInput {
            drag: self.drag_delta.replace([0.; 2]),
            pan: self.pan_delta.replace([0.; 2]),
            move_axes: [side, vertical, forward],
            scroll_steps: self.scroll.replace(0.),
            fast: mods.shift,
            slow: mods.control,
        }
    }

    pub fn advance(
        &self,
        control: &mut CameraControl,
        camera: &mut Camera,
        dt: f32,
        suppress_character_keys: bool,
    ) -> bool {
        control.apply(camera, self.take_input(suppress_character_keys), dt)
    }

    pub fn paint(self: &Rc<Self>, bounds: Bounds<Pixels>, window: &mut Window) {
        let navigation = self.clone();
        window.on_mouse_event(move |event: &MouseDownEvent, phase, window, _| {
            if phase == DispatchPhase::Capture
                && matches!(event.button, MouseButton::Right | MouseButton::Middle)
                && window.is_window_active()
                && bounds.contains(&event.position)
            {
                navigation.drag_button.set(Some(event.button));
                navigation.pointer.set(Some(event.position));
            }
        });
        let navigation = self.clone();
        window.on_mouse_event(move |event: &MouseMoveEvent, phase, _, _| {
            if phase == DispatchPhase::Capture {
                navigation.drag(event);
            }
        });
        let navigation = self.clone();
        window.on_mouse_event(move |event: &MouseUpEvent, phase, _, _| {
            if phase == DispatchPhase::Capture && navigation.drag_button.get() == Some(event.button)
            {
                navigation.drag_button.set(None);
                navigation.pointer.set(None);
            }
        });
        let navigation = self.clone();
        window.on_mouse_event(move |event: &ScrollWheelEvent, phase, window, _| {
            if phase == DispatchPhase::Capture
                && window.is_window_active()
                && bounds.contains(&event.position)
            {
                navigation.wheel(event);
            }
        });
    }

    fn wheel(&self, event: &ScrollWheelEvent) {
        self.modifiers.set(event.modifiers);
        let steps = match event.delta {
            ScrollDelta::Lines(d) => {
                let raw = if d.y != 0. {
                    d.y
                } else if event.modifiers.shift {
                    d.x
                } else {
                    0.
                };
                raw / 3.
            }
            ScrollDelta::Pixels(d) => {
                let dy = f32::from(d.y);
                let dx = f32::from(d.x);
                let raw = if dy != 0. {
                    dy
                } else if event.modifiers.shift {
                    dx
                } else {
                    0.
                };
                raw / 60.
            }
        };
        if steps != 0. {
            self.scroll.set(self.scroll.get() + steps);
        }
    }

    fn drag(&self, event: &MouseMoveEvent) {
        let (Some(button), Some(previous)) = (self.drag_button.get(), self.pointer.get()) else {
            return;
        };
        if event.pressed_button != Some(button) {
            self.drag_button.set(None);
            self.pointer.set(None);
            return;
        };
        self.pointer.set(Some(event.position));
        let delta = event.position - previous;
        let cell = match button {
            MouseButton::Middle => &self.pan_delta,
            _ => &self.drag_delta,
        };
        let [x, y] = cell.get();
        cell.set([x + f32::from(delta.x), y + f32::from(delta.y)]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gpui::{point, px};
    use render_lab::render::CameraMode;

    #[test]
    fn orbit_and_freefly_modes_preserve_pivot_and_handle_wheel_and_vertical_keys() {
        let navigation = Navigation::default();
        let mut control = CameraControl {
            mode: CameraMode::FreeFly,
            ..Default::default()
        };
        let mut camera = Camera::default();
        let initial = camera;

        // FreeFly right-drag rotates around stationary eye and stops after release.
        navigation.drag_button.set(Some(MouseButton::Right));
        navigation.pointer.set(Some(point(px(20.), px(30.))));
        let mut hover = MouseMoveEvent {
            position: point(px(80.), px(45.)),
            pressed_button: Some(MouseButton::Right),
            ..Default::default()
        };
        navigation.drag(&hover);
        assert!(navigation.advance(&mut control, &mut camera, 0.016, false));
        assert!(camera.yaw < initial.yaw && camera.pitch > initial.pitch);
        assert!(camera.eye().abs_diff_eq(initial.eye(), 0.0001));

        let dragged = camera.yaw;
        hover.pressed_button = None;
        navigation.drag(&hover);
        hover.pressed_button = Some(MouseButton::Right);
        hover.position.x += px(50.);
        navigation.drag(&hover);
        assert!(!navigation.advance(&mut control, &mut camera, 0.016, false));
        assert_eq!(camera.yaw, dragged);

        // FreeFly scroll wheel scales fly speed (including Shift+Wheel horizontal delta).
        let wheel_event = ScrollWheelEvent {
            delta: ScrollDelta::Lines(point(3., 0.)),
            modifiers: Modifiers {
                shift: true,
                ..Default::default()
            },
            ..Default::default()
        };
        navigation.wheel(&wheel_event);
        assert!(!navigation.advance(&mut control, &mut camera, 0.016, false));
        assert!(control.speed_scale > 1.0);

        // Q/E + Shift moves vertically at fast speed.
        let before_y = camera.eye().y;
        navigation.key(
            &Keystroke {
                key: "e".into(),
                modifiers: Modifiers {
                    shift: true,
                    ..Default::default()
                },
                ..Default::default()
            },
            true,
        );
        assert!(navigation.advance(&mut control, &mut camera, 0.1, false));
        assert!(camera.eye().y > before_y);
        navigation.clear();

        // Orbit right-drag preserves target and wheel zooms distance.
        control.mode = CameraMode::Orbit;
        let target = camera.target;
        let dist = camera.distance;
        navigation.drag_button.set(Some(MouseButton::Right));
        navigation.pointer.set(Some(point(px(10.), px(10.))));
        navigation.drag(&MouseMoveEvent {
            position: point(px(40.), px(25.)),
            pressed_button: Some(MouseButton::Right),
            ..Default::default()
        });
        navigation.wheel(&ScrollWheelEvent {
            delta: ScrollDelta::Lines(point(0., 3.)),
            ..Default::default()
        });
        assert!(navigation.advance(&mut control, &mut camera, 0.016, false));
        assert!(camera.target.abs_diff_eq(target, 1e-5));
        assert!(camera.distance < dist);

        let mut c = Camera::default();
        let eye = c.eye();
        c.look(0.2, -0.1);
        assert!(c.eye().distance(eye) < 1e-5);
        let direction = (c.target - c.eye()).normalize();
        c.translate(0., 1., 0.1);
        assert!((c.eye() - eye).normalize().dot(direction) > 0.9999);
        let eye = c.eye();
        c.translate(1., 0., 0.1);
        assert!((c.eye() - eye).dot(direction).abs() < 1e-5);
    }
}
