use crate::ui::{test_support::harness, theme::score_color};
use bevy_egui::egui::Shape;

#[test]
fn title_gradient_runs_from_teal_to_blue() {
    let mut h = harness(1440.);
    h.run();
    let title = h
        .output()
        .shapes
        .iter()
        .find_map(|shape| match &shape.shape {
            Shape::Text(text) if text.galley.job.text == "TERRA" => Some(text),
            _ => None,
        })
        .unwrap();
    let vertices = &title.galley.rows[0].visuals.mesh.vertices;
    let left = vertices
        .iter()
        .min_by(|a, b| a.pos.x.total_cmp(&b.pos.x))
        .unwrap();
    let right = vertices
        .iter()
        .max_by(|a, b| a.pos.x.total_cmp(&b.pos.x))
        .unwrap();
    assert_eq!(left.color, score_color(0.45));
    assert_eq!(right.color, score_color(0.80));
    assert_ne!(left.color, right.color);
}

#[test]
fn about_header_shows_tagline() {
    use egui_kittest::kittest::Queryable;
    let mut h = harness(1440.);
    h.run();
    h.get_by_label("About").click();
    h.run();
    let title = h.get_by_label("TERRA").rect();
    let intro = h.get_by_label("Find your place in the world").rect();
    assert!(intro.left() > title.right());
    assert!((intro.center().y - title.center().y).abs() < 2.);
}

#[test]
fn about_tagline_starts_immediately_after_title_on_wide_screens() {
    use egui_kittest::kittest::Queryable;
    for width in [1440., 1920., 2560.] {
        let mut h = harness(width);
        h.run();
        h.get_by_label("About").click();
        h.run();
        let title = h.get_by_label("TERRA").rect();
        let intro = h
            .output()
            .shapes
            .iter()
            .find_map(|shape| match &shape.shape {
                Shape::Text(text) if text.galley.job.text == "Find your place in the world" => {
                    Some(text)
                }
                _ => None,
            })
            .unwrap();
        let gap = intro.pos.x + intro.galley.rect.left() - title.right();
        assert!(
            (9. ..=11.).contains(&gap),
            "tagline gap {gap} at width {width}"
        );
    }
}

#[test]
fn tab_icons_fit_to_the_left_of_labels_on_small_screens() {
    use bevy_egui::egui::Shape;
    use egui_kittest::kittest::Queryable;
    for width in [320., 390., 844.] {
        let mut h = harness(width);
        h.run();
        for label in ["Table", "Map", "About", "Culture", "Weights", "Filters"] {
            let button = h.get_by_label(label).rect();
            let text = h
                .output()
                .shapes
                .iter()
                .find_map(|shape| {
                    if let Shape::Text(text) = &shape.shape
                        && text.galley.job.text == label
                    {
                        return Some(text.galley.rect.translate(text.pos.to_vec2()));
                    }
                    None
                })
                .unwrap();
            let icon = h
                .output()
                .shapes
                .iter()
                .find_map(|shape| {
                    if let Shape::Rect(image) = &shape.shape
                        && image.brush.is_some()
                    {
                        let rect = image.rect;
                        if button.contains_rect(rect) && rect.right() <= text.left() {
                            return Some(rect);
                        }
                    }
                    None
                })
                .unwrap_or_else(|| panic!("missing icon for {label} at {width}"));
            assert!(
                button.contains_rect(text),
                "label {label} overflows at {width}"
            );
            assert!((icon.center().y - text.center().y).abs() < 1.);
            assert!(button.right() <= width);
        }
    }
}
