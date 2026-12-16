//! YOLO pre- and post-processing: letterbox to a square input, decode [1, 4 + classes, anchors], per-class NMS.

use image::{DynamicImage, GenericImageView, imageops::FilterType};
use ndarray::{Array4, ArrayView2};
use serde::Serialize;

#[derive(Serialize, Clone, Debug, PartialEq)]
pub struct Detection {
    pub class_id: usize,
    pub score: f32,
    pub x1: f32,
    pub y1: f32,
    pub x2: f32,
    pub y2: f32,
}

pub struct Letterbox {
    pub scale: f32,
    pub pad_x: f32,
    pub pad_y: f32,
}

/// Resize keeping aspect ratio, pad with gray (114) to `size` x `size`, NCHW float in [0, 1].
pub fn preprocess(img: &DynamicImage, size: u32) -> (Array4<f32>, Letterbox) {
    let (w, h) = img.dimensions();
    let scale = (size as f32 / w as f32).min(size as f32 / h as f32);
    let (nw, nh) = (((w as f32) * scale).round() as u32, ((h as f32) * scale).round() as u32);
    let resized = img.resize_exact(nw, nh, FilterType::Triangle).to_rgb8();
    let (pad_x, pad_y) = ((size - nw) / 2, (size - nh) / 2);
    let mut input = Array4::<f32>::from_elem((1, 3, size as usize, size as usize), 114.0 / 255.0);
    for (x, y, px) in resized.enumerate_pixels() {
        let (xx, yy) = ((x + pad_x) as usize, (y + pad_y) as usize);
        for c in 0..3 {
            input[[0, c, yy, xx]] = px[c] as f32 / 255.0;
        }
    }
    (input, Letterbox { scale, pad_x: pad_x as f32, pad_y: pad_y as f32 })
}

fn iou(a: &Detection, b: &Detection) -> f32 {
    let ix = (a.x2.min(b.x2) - a.x1.max(b.x1)).max(0.0);
    let iy = (a.y2.min(b.y2) - a.y1.max(b.y1)).max(0.0);
    let inter = ix * iy;
    let union = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter;
    if union <= 0.0 { 0.0 } else { inter / union }
}

/// `out` is [4 + classes, anchors] (cx, cy, w, h, scores...). Returns boxes in original image pixels.
pub fn postprocess(out: ArrayView2<f32>, lb: &Letterbox, conf: f32, iou_thr: f32, orig: (u32, u32)) -> Vec<Detection> {
    let classes = out.nrows() - 4;
    let mut dets = Vec::new();
    for a in 0..out.ncols() {
        let (mut best, mut cls) = (0.0f32, 0usize);
        for c in 0..classes {
            let s = out[[4 + c, a]];
            if s > best {
                best = s;
                cls = c;
            }
        }
        if best < conf {
            continue;
        }
        let (cx, cy, w, h) = (out[[0, a]], out[[1, a]], out[[2, a]], out[[3, a]]);
        let un = |v: f32, pad: f32, max: u32| ((v - pad) / lb.scale).clamp(0.0, max as f32);
        dets.push(Detection {
            class_id: cls, score: best,
            x1: un(cx - w / 2.0, lb.pad_x, orig.0), y1: un(cy - h / 2.0, lb.pad_y, orig.1),
            x2: un(cx + w / 2.0, lb.pad_x, orig.0), y2: un(cy + h / 2.0, lb.pad_y, orig.1),
        });
    }
    dets.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut keep: Vec<Detection> = Vec::new();
    for d in dets {
        if keep.iter().all(|k| k.class_id != d.class_id || iou(k, &d) < iou_thr) {
            keep.push(d);
        }
    }
    keep
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array2;

    #[test]
    fn letterbox_keeps_aspect_and_centers() {
        let img = DynamicImage::new_rgb8(1280, 720);
        let (t, lb) = preprocess(&img, 640);
        assert_eq!(t.shape(), &[1, 3, 640, 640]);
        assert!((lb.scale - 0.5).abs() < 1e-6);
        assert_eq!((lb.pad_x, lb.pad_y), (0.0, 140.0));
    }

    #[test]
    fn decode_maps_back_and_nms_removes_duplicates() {
        // 2 classes, 3 anchors: two overlapping class-0 boxes and one class-1 box.
        let mut out = Array2::<f32>::zeros((6, 3));
        for (a, (cx, cy, w, h, s0, s1)) in [(320.0, 320.0, 100.0, 100.0, 0.9, 0.0), (322.0, 321.0, 100.0, 100.0, 0.8, 0.0),
                                            (100.0, 200.0, 40.0, 80.0, 0.0, 0.7)].into_iter().enumerate() {
            for (r, v) in [cx, cy, w, h, s0, s1].into_iter().enumerate() {
                out[[r, a]] = v;
            }
        }
        let lb = Letterbox { scale: 0.5, pad_x: 0.0, pad_y: 140.0 };
        let d = postprocess(out.view(), &lb, 0.25, 0.45, (1280, 720));
        assert_eq!(d.len(), 2);
        assert_eq!(d[0].class_id, 0);
        assert!((d[0].x1 - 540.0).abs() < 1e-3 && (d[0].y1 - 260.0).abs() < 1e-3);
        assert_eq!(d[1].class_id, 1);
    }
}
