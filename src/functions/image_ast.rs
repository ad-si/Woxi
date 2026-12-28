use super::*;
use crate::functions::math_ast::rat_reduce;
use crate::syntax::ImageType;
use std::borrow::Cow;
use std::sync::Arc;

// ─── Helpers ────────────────────────────────────────────────────────────────

/// The image behind a `Texture[…]` argument: an image as is, or any other
/// expression (typically a `Graphics`, which `Texture` accepts) rasterized
/// to one. `None` when it does not evaluate to an image.
pub fn texture_source_image(arg: &Expr) -> Option<Expr> {
  if matches!(arg, Expr::Image { .. }) {
    return Some(arg.clone());
  }
  let value = crate::evaluator::evaluate_expr_to_expr(arg).ok()?;
  if matches!(value, Expr::Image { .. }) {
    return Some(value);
  }
  let call = call1("Rasterize", value);
  crate::evaluator::evaluate_expr_to_expr(&call)
    .ok()
    .filter(|v| matches!(v, Expr::Image { .. }))
}

/// Convert an Expr::Image to an `image::DynamicImage`.
pub fn expr_to_dynamic_image(
  width: u32,
  height: u32,
  channels: u8,
  data: &[f64],
) -> image::DynamicImage {
  match channels {
    1 => {
      let buf: Vec<u8> = data
        .iter()
        .map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8)
        .collect();
      let gray = image::GrayImage::from_raw(width, height, buf).unwrap();
      image::DynamicImage::ImageLuma8(gray)
    }
    3 => {
      let buf: Vec<u8> = data
        .iter()
        .map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8)
        .collect();
      let rgb = image::RgbImage::from_raw(width, height, buf).unwrap();
      image::DynamicImage::ImageRgb8(rgb)
    }
    4 => {
      let buf: Vec<u8> = data
        .iter()
        .map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8)
        .collect();
      let rgba = image::RgbaImage::from_raw(width, height, buf).unwrap();
      image::DynamicImage::ImageRgba8(rgba)
    }
    2 => {
      let buf: Vec<u8> = data
        .iter()
        .map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8)
        .collect();
      let la = image::GrayAlphaImage::from_raw(width, height, buf).unwrap();
      image::DynamicImage::ImageLumaA8(la)
    }
    // An image with more channels (a multispectral one) shows its first
    // three as red, green and blue.
    n => {
      let buf: Vec<u8> = data
        .chunks(n as usize)
        .flat_map(|px| px[..3].iter())
        .map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8)
        .collect();
      let rgb = image::RgbImage::from_raw(width, height, buf).unwrap();
      image::DynamicImage::ImageRgb8(rgb)
    }
  }
}

/// Encode an Expr::Image's pixel data to in-memory file bytes in a raster
/// format. Unlike `export_image`, this writes to a buffer rather than a path,
/// so it works in the browser (WASM) where `Export` has no filesystem. The
/// `image` crate's encoders compile to `wasm32`; only the SVG rasterizer
/// (resvg) is native-only, so plots must be exported as SVG instead.
pub fn export_image_bytes(
  fmt: &str,
  width: u32,
  height: u32,
  channels: u8,
  data: &[f64],
) -> Result<Vec<u8>, InterpreterError> {
  use std::io::Cursor;
  let format = match fmt {
    "PNG" => image::ImageFormat::Png,
    "JPG" | "JPEG" => image::ImageFormat::Jpeg,
    "GIF" => image::ImageFormat::Gif,
    "BMP" => image::ImageFormat::Bmp,
    "TIF" | "TIFF" => image::ImageFormat::Tiff,
    _ => {
      return Err(InterpreterError::EvaluationError(format!(
        "Export: unsupported image format \"{fmt}\""
      )));
    }
  };
  let dyn_img = expr_to_dynamic_image(width, height, channels, data);
  // JPEG has no alpha channel; flatten to RGB so encoding a 4-channel image
  // doesn't fail.
  let dyn_img = if matches!(format, image::ImageFormat::Jpeg) {
    image::DynamicImage::ImageRgb8(dyn_img.to_rgb8())
  } else {
    dyn_img
  };
  let mut buf = Cursor::new(Vec::new());
  dyn_img.write_to(&mut buf, format).map_err(|e| {
    InterpreterError::EvaluationError(format!(
      "Export: image encode error: {e}"
    ))
  })?;
  Ok(buf.into_inner())
}

/// Convert an `image::DynamicImage` to an Expr::Image (normalized [0,1] f64).
fn dynamic_image_to_expr(img: &image::DynamicImage) -> Expr {
  let width = img.width();
  let height = img.height();
  match img {
    image::DynamicImage::ImageLuma8(g) => {
      let data: Vec<f64> =
        g.as_raw().iter().map(|&v| v as f64 / 255.0).collect();
      Expr::Image {
        color_space: None,
        display_size: None,
        width,
        height,
        channels: 1,
        data: Arc::new(data),
        image_type: ImageType::Byte,
      }
    }
    image::DynamicImage::ImageRgba8(rgba) => {
      let data: Vec<f64> =
        rgba.as_raw().iter().map(|&v| v as f64 / 255.0).collect();
      Expr::Image {
        color_space: None,
        display_size: None,
        width,
        height,
        channels: 4,
        data: Arc::new(data),
        image_type: ImageType::Byte,
      }
    }
    _ => {
      // Convert to RGB8 for other formats
      let rgb = img.to_rgb8();
      let data: Vec<f64> =
        rgb.as_raw().iter().map(|&v| v as f64 / 255.0).collect();
      Expr::Image {
        color_space: None,
        display_size: None,
        width,
        height,
        channels: 3,
        data: Arc::new(data),
        image_type: ImageType::Byte,
      }
    }
  }
}

/// Encode an Expr::Image as a base64 PNG data URI `<img>` tag.
///
/// `display_size` is the `ImageSize` the image is shown at. As in WL, the
/// pixels are shown as blocks, never smoothed: the embedded raster is
/// enlarged by nearest-neighbor sampling to (at least) 300 dpi of the
/// displayed size, which is what WL's SVG export embeds, and marked for
/// pixelated scaling.
pub fn image_to_html_img(
  width: u32,
  height: u32,
  channels: u8,
  data: &[f64],
  display_size: Option<(u32, u32)>,
) -> String {
  let (box_w, box_h) = display_size.unwrap_or((width, height));
  let (shown_w, shown_h) = image_fitted_size(width, height, display_size);
  let b64 = blocky_png_base64(
    width,
    height,
    channels,
    data,
    (shown_w as f64, shown_h as f64),
  );
  // A box of another aspect ratio than the image's (`ImageSize -> {w, h}`)
  // keeps its size, with the picture centered in it.
  let offset = |outer: u32, inner: u32| {
    let pad = f64::from(outer.saturating_sub(inner)) / 2.0;
    format!("{pad}")
  };
  let placement = if (box_w, box_h) == (shown_w, shown_h) {
    String::new()
  } else {
    format!(
      " x='{}' y='{}'",
      offset(box_w, shown_w),
      offset(box_h, shown_h)
    )
  };
  format!(
    "<svg xmlns='http://www.w3.org/2000/svg' width='{box_w}' height='{box_h}'>\
     <image href='data:image/png;base64,{b64}'{placement} width='{shown_w}' height='{shown_h}'{IMAGE_RENDERING_ATTRS}/>\
     </svg>"
  )
}

/// The size an image of `width` × `height` pixels is drawn at inside its
/// `ImageSize` box `display_size`: as large as fits, keeping its aspect
/// ratio (its pixel size when it has no box).
pub(crate) fn image_fitted_size(
  width: u32,
  height: u32,
  display_size: Option<(u32, u32)>,
) -> (u32, u32) {
  let Some((box_w, box_h)) = display_size else {
    return (width, height);
  };
  if width == 0 || height == 0 {
    return (box_w, box_h);
  }
  let scale = (f64::from(box_w) / f64::from(width))
    .min(f64::from(box_h) / f64::from(height));
  let fit = |v: u32, limit: u32| {
    ((f64::from(v) * scale).round() as u32).clamp(1, limit.max(1))
  };
  (fit(width, box_w), fit(height, box_h))
}

/// The `ImageSize` option value of an image shown in the box `(w, h)`: the
/// width alone when the box has the image's own aspect ratio (it was given
/// as `ImageSize -> w` or fits it exactly), else the whole `{w, h}` box.
pub(crate) fn image_size_option_value(
  width: u32,
  height: u32,
  (w, h): (u32, u32),
) -> Expr {
  if image_fitted_size(width, height, Some((w, h))) == (w, h) {
    Expr::Integer(i128::from(w))
  } else {
    Expr::List(
      vec![Expr::Integer(i128::from(w)), Expr::Integer(i128::from(h))].into(),
    )
  }
}

/// The attributes that make an SVG `<image>` scale its raster without
/// smoothing (the SVG 1.1 hint and the CSS property, for every renderer).
pub(crate) const IMAGE_RENDERING_ATTRS: &str =
  " image-rendering='optimizeSpeed' style='image-rendering:pixelated'";

/// An image's pixels as a base64 PNG for showing at `shown` points, its
/// pixels enlarged into blocks by nearest-neighbor sampling to WL's
/// 300 dpi (see [`image_block_factor`]).
pub(crate) fn blocky_png_base64(
  width: u32,
  height: u32,
  channels: u8,
  data: &[f64],
  shown: (f64, f64),
) -> String {
  let mut dyn_img = expr_to_dynamic_image(width, height, channels, data);
  let shown = (
    shown.0.max(0.0).round() as u32,
    shown.1.max(0.0).round() as u32,
  );
  let factor = image_block_factor((width, height), shown);
  if factor > 1 {
    dyn_img = dyn_img.resize_exact(
      width * factor,
      height * factor,
      image::imageops::FilterType::Nearest,
    );
  }
  let mut buf = Vec::new();
  dyn_img
    .write_to(&mut std::io::Cursor::new(&mut buf), image::ImageFormat::Png)
    .expect("PNG encoding failed");
  base64::Engine::encode(&base64::engine::general_purpose::STANDARD, &buf)
}

/// The whole number of raster pixels per image pixel that brings an image
/// of `pixels` shown at `shown` points to WL's 300 dpi, or 1 when it
/// already has the resolution (or the enlarged raster would pass 4096
/// pixels a side).
pub(crate) fn image_block_factor(
  (width, height): (u32, u32),
  (shown_w, shown_h): (u32, u32),
) -> u32 {
  const DPI_SCALE: f64 = 300.0 / 72.0;
  const MAX_SIDE: u32 = 4096;
  if width == 0 || height == 0 {
    return 1;
  }
  let need =
    |shown: u32, px: u32| (shown as f64 * DPI_SCALE / px as f64).ceil();
  let factor = need(shown_w, width).max(need(shown_h, height)).max(1.0) as u32;
  if width.saturating_mul(factor) > MAX_SIDE
    || height.saturating_mul(factor) > MAX_SIDE
  {
    1
  } else {
    factor
  }
}

/// A standalone SVG *document* wrapping an image's raster as a base64 PNG.
///
/// Same body as [`image_to_html_img`], but prefixed with the XML declaration
/// that wolframscript emits for `Export[…, "SVG"]` / `ExportString[img,
/// "SVG"]`.  Use this for file/string export (where the SVG stands alone);
/// use [`image_to_html_img`] for inline HTML display, where a leading
/// `<?xml?>` processing instruction would be invalid.
pub fn image_to_svg_document(
  width: u32,
  height: u32,
  channels: u8,
  data: &[f64],
  display_size: Option<(u32, u32)>,
) -> String {
  format!(
    "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n{}",
    image_to_html_img(width, height, channels, data, display_size)
  )
}

/// `Magnify[image]` / `Magnify[image, s]` as the image it displays: the
/// same raster shown at `s` times its display size (its `ImageSize`, or its
/// pixel dimensions without one). `None` when `expr` is not a magnified
/// image or the factor is not a positive number.
pub fn magnified_image(expr: &Expr) -> Option<Expr> {
  let Expr::FunctionCall { name, args } = expr else {
    return None;
  };
  if name != "Magnify" || args.is_empty() || args.len() > 2 {
    return None;
  }
  let factor = match args.get(1) {
    Some(f) => crate::functions::math_ast::try_eval_to_f64(f)?,
    None => 1.0,
  };
  if !(factor.is_finite() && factor > 0.0) {
    return None;
  }
  let mut image = args[0].clone();
  let Expr::Image {
    width,
    height,
    display_size,
    ..
  } = &mut image
  else {
    return None;
  };
  let (w, h) = display_size.unwrap_or((*width, *height));
  let scale = |v: u32| ((v as f64 * factor).round() as u32).max(1);
  *display_size = Some((scale(w), scale(h)));
  Some(image)
}

// ─── Core functions (Phase 1) ──────────────────────────────────────────────

/// Image[data] / Image[data, type] / Image[data, type, opts…] — construct
/// an image from nested lists. The optional type argument is one of
/// "Bit", "Byte", "Bit16", "Real32", "Real64". Extra arguments are
/// treated as options like `ColorSpace -> ...` and `Interleaving -> ...`;
/// unknown options are accepted and currently ignored.
pub fn image_constructor_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let mut result = image_constructor_base(args)?;
  if let Expr::Image {
    width,
    height,
    display_size,
    ..
  } = &mut result
    && let Some(size) = image_size_option(&args[1..], *width, *height)
  {
    *display_size = Some(size);
  }
  Ok(result)
}

/// Resolve an `ImageSize -> n` / `ImageSize -> {w, h}` option into the pixel
/// size an image of `width` x `height` is displayed at.  A single number
/// fixes the width; a pair is a bounding box the image is scaled to fit
/// while keeping its aspect ratio (an `Automatic` side leaves the other
/// side to decide).
pub(crate) fn image_size_option(
  opts: &[Expr],
  width: u32,
  height: u32,
) -> Option<(u32, u32)> {
  if width == 0 || height == 0 {
    return None;
  }
  let number = |e: &Expr| match e {
    Expr::Integer(n) if *n > 0 => Some(*n as f64),
    Expr::Real(f) if *f > 0.0 => Some(*f),
    _ => None,
  };
  let value = opts.iter().find_map(|opt| match opt {
    Expr::Rule {
      pattern,
      replacement,
    } if matches!(pattern.as_ref(), Expr::Identifier(n) if n == "ImageSize") => {
      Some(replacement.as_ref())
    }
    _ => None,
  })?;
  // `{w}` is the same as `w` (as for graphics, see `parse_image_size`).
  let value = match value {
    Expr::List(dims) if dims.len() == 1 => &dims[0],
    other => other,
  };
  let scale = match value {
    // `Automatic` leaves that side of the bounding box unconstrained, so
    // `{w, Automatic}` fixes the width and `{Automatic, h}` the height.
    Expr::List(dims) if dims.len() == 2 => {
      let is_auto =
        |e: &Expr| matches!(e, Expr::Identifier(n) if n == "Automatic");
      match (is_auto(&dims[0]), is_auto(&dims[1])) {
        (false, true) => number(&dims[0])? / width as f64,
        (true, false) => number(&dims[1])? / height as f64,
        _ => {
          // A full `{w, h}` box is kept as given; the image is drawn as
          // large as fits inside it (see `image_fitted_size`).
          let (bw, bh) = (number(&dims[0])?, number(&dims[1])?);
          return Some((
            (bw.round() as u32).max(1),
            (bh.round() as u32).max(1),
          ));
        }
      }
    }
    other => number(other)? / width as f64,
  };
  Some((
    ((width as f64 * scale).round() as u32).max(1),
    ((height as f64 * scale).round() as u32).max(1),
  ))
}

fn image_constructor_base(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.is_empty() {
    return Err(InterpreterError::EvaluationError(
      "Image expects at least 1 argument".into(),
    ));
  }
  let unevaluated = || unevaluated("Image", args);

  // Image[image] is idempotent: wolframscript returns the inner image
  // unchanged.
  if args.len() == 1
    && let Expr::Image { .. } = &args[0]
  {
    return Ok(args[0].clone());
  }

  // The second positional arg is a type tag (string or identifier).
  let parse_type = |e: &Expr| -> Option<ImageType> {
    let s = match e {
      Expr::String(s) | Expr::Identifier(s) => Some(s.as_str()),
      _ => None,
    }?;
    match s {
      "Bit" => Some(ImageType::Bit),
      "Byte" | "UnsignedInteger8" => Some(ImageType::Byte),
      "Bit16" | "UnsignedInteger16" => Some(ImageType::Bit16),
      "Real32" => Some(ImageType::Real32),
      // "Real" is the legacy spelling of "Real64".
      "Real64" | "Real" => Some(ImageType::Real64),
      _ => None,
    }
  };

  let mut requested_type: Option<ImageType> = None;
  let mut opt_start = 1;
  if let Some(second) = args.get(1)
    && !matches!(second, Expr::Rule { .. } | Expr::RuleDelayed { .. })
  {
    if let Some(ty) = parse_type(second) {
      requested_type = Some(ty);
      opt_start = 2;
    } else {
      let shown = match second {
        Expr::String(s) => s.clone(),
        e => expr_to_string(e),
      };
      crate::emit_message(&format!(
        "Image::imgdtype: The specified data type {shown} should be \"Bit\", \"Byte\", \"Bit16\", \"Real32\" or \"Real64\"."
      ));
      return Ok(unevaluated());
    }
  }

  // A `ColorProfileData` color space has to hold an ICC profile, which
  // starts with a 128-byte header; anything shorter is no profile, and the
  // image is no image.
  if let Some(profile) = args[opt_start..].iter().find_map(|o| match o {
    Expr::Rule {
      pattern,
      replacement,
    } if matches!(pattern.as_ref(), Expr::Identifier(n) if n == "ColorSpace") => {
      match replacement.as_ref() {
        p @ Expr::FunctionCall { name, .. } if name == "ColorProfileData" => {
          Some(p)
        }
        _ => None,
      }
    }
    _ => None,
  }) && !icc_profile_plausible(profile)
  {
    let shown = crate::syntax::expr_to_output(profile);
    crate::emit_message(&format!(
      "ColorProfileData::iccinv: Invalid ColorProfileData object {shown}."
    ));
    crate::emit_message(&format!(
      "Image::imgcstype: {shown} is an invalid color space specification."
    ));
    return Ok(unevaluated());
  }

  // `Interleaving -> False` gives the data channel-first, `{c, h, w}`:
  // transpose it to the interleaved `{h, w, c}` layout and build from that.
  let interleaving_false = |o: &Expr| {
    matches!(o, Expr::Rule { pattern, replacement }
      if matches!(pattern.as_ref(), Expr::Identifier(n) if n == "Interleaving")
        && matches!(replacement.as_ref(), Expr::Identifier(b) if b == "False"))
  };
  // The planes may sit inside a NumericArray / RawArray wrapper, which is
  // kept around the transposed data.
  let planes = match &args[0] {
    Expr::FunctionCall { name, args: na }
      if name == "NumericArray" && !na.is_empty() =>
    {
      &na[0]
    }
    Expr::FunctionCall { name, args: ra }
      if name == "RawArray" && ra.len() >= 2 =>
    {
      &ra[1]
    }
    other => other,
  };
  if args[opt_start..].iter().any(interleaving_false)
    && matches!(planes, Expr::List(planes)
      if planes.iter().all(|p| matches!(p, Expr::List(rows)
        if rows.iter().all(|r| matches!(r, Expr::List(_))))))
  {
    // The number of planes is the channel count the color space must
    // accept (an interleaved array mistaken as planar has hundreds).
    if let Expr::List(planes) = planes
      && let Some(space) = color_space_option(&args[opt_start..])
      && let Some(base) = color_space_components(&space)
      && planes.len() != base as usize
      && planes.len() != base as usize + 1
    {
      crate::emit_message(&format!(
        "Image::imgcsmis: The specified color space {space} and the number of channels {} are not compatible.",
        planes.len()
      ));
      return Ok(unevaluated());
    }
    let transposed = crate::evaluator::evaluate_expr_to_expr(&call(
      "Transpose",
      vec![
        planes.clone(),
        Expr::List(
          vec![Expr::Integer(3), Expr::Integer(1), Expr::Integer(2)].into(),
        ),
      ],
    ))?;
    let interleaved = match &args[0] {
      Expr::FunctionCall {
        name,
        args: wrapper,
      } if name == "NumericArray" => {
        let mut wrapper = wrapper.to_vec();
        wrapper[0] = transposed;
        call("NumericArray", wrapper)
      }
      Expr::FunctionCall {
        name,
        args: wrapper,
      } if name == "RawArray" => {
        let mut wrapper = wrapper.to_vec();
        wrapper[1] = transposed;
        call("RawArray", wrapper)
      }
      _ => transposed,
    };
    let mut new_args = vec![interleaved];
    new_args
      .extend(args[1..].iter().filter(|o| !interleaving_false(o)).cloned());
    return image_constructor_ast(&new_args);
  }

  // Treat the remaining args as options. Only Rule/RuleDelayed shapes are
  // accepted; anything else aborts to keep nonsense calls from sneaking
  // through.
  for opt in &args[opt_start..] {
    if !matches!(opt, Expr::Rule { .. } | Expr::RuleDelayed { .. }) {
      return Err(InterpreterError::EvaluationError(format!(
        "Image: extra argument is not a Rule option: {}",
        expr_to_string(opt)
      )));
    }
  }

  // `Image[Graphics[…]]` is the rasterized graphic; options such as
  // `ImageSize` only affect how it is displayed, not its pixel data.
  // An explicit `ImageSize -> {w, h}` pins both dimensions, so the graphic
  // is laid out at exactly that pixel size.
  #[cfg(not(target_arch = "wasm32"))]
  {
    let graphics_call = match &args[0] {
      Expr::FunctionCall { name, .. } if name == "Graphics" => {
        Some(args[0].clone())
      }
      Expr::Graphics {
        structure: Some(s),
        is_3d: false,
        ..
      } if matches!(s.as_ref(), Expr::FunctionCall { name, .. } if name == "Graphics") => {
        Some(s.as_ref().clone())
      }
      _ => None,
    };
    if let Some(call) = graphics_call {
      if let Some(size) = pixel_size_option(&args[opt_start..])
        && let Expr::FunctionCall { name, args: gargs } = &call
      {
        let mut gargs: Vec<Expr> = gargs
          .iter()
          .filter(|a| {
            !matches!(a, Expr::Rule { pattern, .. }
              if matches!(pattern.as_ref(), Expr::Identifier(n) if n == "ImageSize"))
          })
          .cloned()
          .collect();
        gargs.push(rule_expr(id_expr("ImageSize"), size));
        let sized = Expr::FunctionCall {
          name: name.clone(),
          args: gargs.into(),
        };
        return rasterize_ast(&[sized]);
      }
      return rasterize_ast(&[call]);
    }
    if matches!(&args[0], Expr::Graphics { .. }) {
      return rasterize_ast(&args[..1]);
    }
  }

  // Image[image, type] re-quantizes the NORMALIZED data into the new
  // type (unlike raw list input, which is read on the type's own scale).
  if let Expr::Image {
    width,
    height,
    channels,
    ref data,
    color_space,
    ..
  } = args[0]
  {
    let ty = requested_type.unwrap_or(ImageType::Real32);
    let quant = match ty {
      ImageType::Bit => Some(1.0),
      ImageType::Byte => Some(255.0),
      ImageType::Bit16 => Some(65535.0),
      _ => None,
    };
    let new_data: Vec<f64> = match quant {
      Some(m) => data
        .iter()
        .map(|&v| (v * m).round_ties_even().clamp(0.0, m) / m)
        .collect(),
      None => data.as_ref().clone(),
    };
    return Ok(Expr::Image {
      color_space,
      display_size: None,
      width,
      height,
      channels,
      data: Arc::new(new_data),
      image_type: ty,
    });
  }

  // `Image[NumericArray[data, type]]` / `Image[RawArray[type, data]]` —
  // unwrap to the nested list and pick up the dtype if not already given.
  // RawArray (the legacy spelling embedded in `CompressedData` payloads,
  // e.g. from `Image[CompressedData["…"]]` in saved notebooks) puts the
  // type string first and the data second. A `SparseArray` is read as
  // the dense array it stands for.
  let densified;
  let raw_arg = match &args[0] {
    Expr::FunctionCall { name, .. } if name == "SparseArray" => {
      densified = crate::evaluator::evaluate_expr_to_expr(&call(
        "Normal",
        vec![args[0].clone()],
      ))?;
      &densified
    }
    Expr::FunctionCall {
      name: ra_name,
      args: ra_args,
    } if ra_name == "RawArray" && ra_args.len() >= 2 => {
      if requested_type.is_none() {
        let s = match &ra_args[0] {
          Expr::String(s) | Expr::Identifier(s) => Some(s.as_str()),
          _ => None,
        };
        requested_type = match s {
          Some("Bit") => Some(ImageType::Bit),
          Some("Byte" | "UnsignedInteger8") => Some(ImageType::Byte),
          Some("Bit16" | "UnsignedInteger16") => Some(ImageType::Bit16),
          Some("Real32") => Some(ImageType::Real32),
          Some("Real64") => Some(ImageType::Real64),
          _ => None,
        };
      }
      &ra_args[1]
    }
    Expr::FunctionCall {
      name: na_name,
      args: na_args,
    } if na_name == "NumericArray" && !na_args.is_empty() => {
      if requested_type.is_none()
        && let Some(ty) = na_args.get(1)
      {
        let s = match ty {
          Expr::String(s) | Expr::Identifier(s) => Some(s.as_str()),
          _ => None,
        };
        requested_type = match s {
          Some("Bit") => Some(ImageType::Bit),
          Some("Byte" | "UnsignedInteger8") => Some(ImageType::Byte),
          Some("Bit16" | "UnsignedInteger16") => Some(ImageType::Bit16),
          Some("Real32") => Some(ImageType::Real32),
          Some("Real64") => Some(ImageType::Real64),
          _ => None,
        };
      }
      &na_args[0]
    }
    other => other,
  };

  // Parse a strictly rectangular rank-2 or rank-3 numeric array. Any
  // shape or value problem gets wolframscript's imgarray message and an
  // unevaluated echo.
  let invalid = || {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "Image::imgarray: The specified argument ",
      &args[0],
      " should be an array of rank 2 or 3 with machine-sized numbers.",
    ));
  };
  let parsed = parse_image_array(raw_arg);
  let Some((width, height, channels, mut data)) = parsed else {
    invalid();
    return Ok(unevaluated());
  };

  // An explicit `ColorSpace` has to agree with how many channels the data
  // actually carries — one per component, plus an optional alpha channel.
  // wolframscript rejects the pair outright rather than reinterpreting the
  // data, so `Image[{{0, 128, 255}, {255, 128, 0}}, ColorSpace -> "RGB"]`
  // (a one-channel 3x2 image) is an error, not a 1x2 RGB image.
  let explicit_space = color_space_option(&args[opt_start..]);
  if let Some(space) = explicit_space.clone()
    && let Some(base) = color_space_components(&space)
    && channels != base
    && channels != base + 1
  {
    crate::emit_message(&format!(
      "Image::imgcsmis: The specified color space {space} and the number of channels {channels} are not compatible."
    ));
    return Ok(unevaluated());
  }

  // Integer-typed images read raw values on their own scale (a real 0.5
  // with "Byte" is the byte value 0.5, rounded half-even and clamped) and
  // store them normalized to [0, 1].
  let quant: Option<f64> = match requested_type {
    Some(ImageType::Bit) => Some(1.0),
    Some(ImageType::Byte) => Some(255.0),
    Some(ImageType::Bit16) => Some(65535.0),
    _ => None,
  };
  if let Some(m) = quant {
    for v in &mut data {
      *v = v.round_ties_even().clamp(0.0, m) / m;
    }
  }

  Ok(Expr::Image {
    // An explicit color space is remembered (ImageColorSpace, Options).
    color_space: explicit_space
      .as_deref()
      .and_then(color_space_tag)
      .or((channels > 3 && explicit_space.is_none()).then_some("Automatic")),
    display_size: None,
    width,
    height,
    channels,
    data: Arc::new(data),
    image_type: requested_type.unwrap_or(ImageType::Real32),
  })
}

/// Whether `ColorProfileData[icc, space, pcs]` could hold an ICC profile:
/// its bytes are at least the 128-byte profile header long and carry the
/// header's `acsp` signature at offset 36.
fn icc_profile_plausible(profile: &Expr) -> bool {
  let Expr::FunctionCall { args, .. } = profile else {
    return false;
  };
  let bytes = match args.first() {
    Some(Expr::FunctionCall { name, args: na })
      if (name == "NumericArray" || name == "ByteArray") && !na.is_empty() =>
    {
      &na[0]
    }
    Some(other) => other,
    None => return false,
  };
  let Expr::List(items) = bytes else {
    return false;
  };
  items.len() >= 128
    && items[36..40]
      .iter()
      .zip(b"acsp")
      .all(|(b, c)| matches!(b, Expr::Integer(v) if *v == i128::from(*c)))
}

/// The color space named by a `ColorSpace -> …` option among `opts`: a
/// name, or the data space of a `ColorProfileData[icc, space, pcs]`
/// profile.
fn color_space_option(opts: &[Expr]) -> Option<String> {
  opts.iter().find_map(|opt| match opt {
    Expr::Rule {
      pattern,
      replacement,
    } if matches!(pattern.as_ref(), Expr::Identifier(n) | Expr::String(n) if n == "ColorSpace") => {
      match replacement.as_ref() {
        Expr::String(s) | Expr::Identifier(s) => Some(s.clone()),
        Expr::FunctionCall { name, args }
          if name == "ColorProfileData" && args.len() >= 2 =>
        {
          match &args[1] {
            Expr::String(s) => Some(s.clone()),
            _ => None,
          }
        }
        _ => None,
      }
    }
    _ => None,
  })
}

/// How many color components a named color space has, ignoring alpha.
/// `None` for a name Woxi does not know, which then goes unchecked.
fn color_space_components(name: &str) -> Option<u8> {
  match name {
    "Grayscale" => Some(1),
    "RGB" | "HSB" | "LAB" | "LCH" | "LUV" | "XYZ" => Some(3),
    "CMYK" => Some(4),
    _ => None,
  }
}

/// Extract (width, height, channels, row-major interleaved data) from a
/// rectangular rank-2 or rank-3 nested list; None for anything malformed.
/// A rank-3 array with single-element pixels collapses to one channel.
fn parse_image_array(arg: &Expr) -> Option<(u32, u32, u8, Vec<f64>)> {
  let Expr::List(rows) = arg else { return None };
  if rows.is_empty() {
    return None;
  }
  let Expr::List(first_row) = &rows[0] else {
    return None;
  };
  if first_row.is_empty() {
    return None;
  }
  let width = first_row.len();
  let height = rows.len();
  let is_color = matches!(&first_row[0], Expr::List(_));
  let channels = if is_color {
    match &first_row[0] {
      Expr::List(pixel) if !pixel.is_empty() => pixel.len(),
      _ => return None,
    }
  } else {
    1
  };
  if channels > u8::MAX as usize {
    return None;
  }

  let mut data = Vec::with_capacity(width * height * channels);
  let leaf = |e: &Expr| -> Option<f64> {
    if matches!(e, Expr::List(_)) {
      return None;
    }
    let v = crate::functions::math_ast::try_eval_to_f64(e)?;
    v.is_finite().then_some(v)
  };
  for row in rows {
    let Expr::List(items) = row else { return None };
    if items.len() != width {
      return None;
    }
    for cell in items {
      if is_color {
        let Expr::List(pixel) = cell else { return None };
        if pixel.len() != channels {
          return None;
        }
        for v in pixel {
          data.push(leaf(v)?);
        }
      } else {
        data.push(leaf(cell)?);
      }
    }
  }
  Some((width as u32, height as u32, channels as u8, data))
}

/// Helper: extract f64 from Expr, resolving constants and arithmetic
fn expr_to_f64(expr: &Expr) -> Result<f64, InterpreterError> {
  crate::functions::math_ast::try_eval_to_f64(expr).ok_or_else(|| {
    InterpreterError::EvaluationError(format!(
      "Image: expected a number, got {}",
      expr_to_string(expr)
    ))
  })
}

/// ImageQ[expr] - True if Expr::Image, False otherwise
pub fn image_q_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "ImageQ expects exactly 1 argument".into(),
    ));
  }
  let is_image =
    matches!(&args[0], Expr::Image { .. }) || is_valid_image3d(&args[0]);
  Ok(bool_expr(is_image))
}

/// `Image3D[{img1, img2, …}]` stacks equally sized 2D images into a volume.
/// Returns `{width, height, depth}`, the channel count and the shared type.
fn image_stack_info(e: &Expr) -> Option<(Vec<i128>, usize, ImageType)> {
  let Expr::FunctionCall { name, args } = e else {
    return None;
  };
  if name != "Image3D" || args.is_empty() {
    return None;
  }
  let Expr::List(items) = &args[0] else {
    return None;
  };
  let Some(Expr::Image {
    width,
    height,
    channels,
    image_type,
    ..
  }) = items.first()
  else {
    return None;
  };
  let same = items.iter().all(|it| {
    matches!(it, Expr::Image { width: w, height: h, channels: c, .. }
      if w == width && h == height && c == channels)
  });
  same.then(|| {
    (
      vec![*width as i128, *height as i128, items.len() as i128],
      *channels as usize,
      *image_type,
    )
  })
}

/// The slices of a volume as 2D images, front to back: the images of a
/// stacked `Image3D[{img1, …}]`, or one `Image[plane, type]` per plane of
/// `Image3D[data]` / `Image3D[NumericArray[data, …], type]`. The canonical
/// view of a volume for `ImageData` and `Image3DSlices`.
pub fn image3d_slices(e: &Expr) -> Option<Vec<Expr>> {
  if image_stack_info(e).is_some() {
    let Expr::FunctionCall { args, .. } = e else {
      return None;
    };
    let Expr::List(items) = &args[0] else {
      return None;
    };
    return Some(items.iter().cloned().collect());
  }
  let t = image3d_type(e)?;
  let Expr::FunctionCall { args, .. } = e else {
    return None;
  };
  let data = match &args[0] {
    Expr::FunctionCall { name, args: na }
      if name == "NumericArray" && !na.is_empty() =>
    {
      &na[0]
    }
    other => other,
  };
  let Expr::List(planes) = data else {
    return None;
  };
  let tag = match t {
    ImageType::Bit => "Bit",
    ImageType::Byte => "Byte",
    ImageType::Bit16 => "Bit16",
    ImageType::Real32 => "Real32",
    ImageType::Real64 => "Real64",
  };
  planes
    .iter()
    .map(|plane| {
      crate::evaluator::evaluate_expr_to_expr(&call(
        "Image",
        vec![plane.clone(), str_expr(tag)],
      ))
      .ok()
    })
    .collect()
}

/// `Image3DSlices[vol]` — the slices of a volume; `Image3DSlices[vol, n]` the
/// `n`-th, `Image3DSlices[vol, {n1, …}]` a list of them.
pub fn image3d_slices_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  // Only slicing along the depth axis (direction 1) is supported.
  if args.len() == 3 && !matches!(args[2], Expr::Integer(1)) {
    return Ok(unevaluated("Image3DSlices", args));
  }
  let Some(slices) = args.first().and_then(image3d_slices) else {
    return Ok(unevaluated("Image3DSlices", args));
  };
  let len = slices.len() as i128;
  let pick = |n: &Expr| -> Option<Expr> {
    let Expr::Integer(k) = n else { return None };
    (1..=len)
      .contains(k)
      .then(|| slices[(*k - 1) as usize].clone())
  };
  let invalid = |spec: &Expr| {
    crate::emit_message(&crate::syntax::format_message_pieces(&[
      crate::syntax::MessagePiece::Text(format!(
        "Image3DSlices::slices: Expecting All, an integer value or a vector of integer values between 1 and {len} instead of "
      )),
      crate::syntax::MessagePiece::Expr(spec),
      crate::syntax::MessagePiece::Text(".".to_string()),
    ]));
    Ok(unevaluated("Image3DSlices", args))
  };
  match args.get(1) {
    None => Ok(Expr::List(slices.into())),
    Some(Expr::Identifier(a)) if a == "All" => Ok(Expr::List(slices.into())),
    Some(spec @ Expr::List(ns)) => {
      match ns.iter().map(pick).collect::<Option<Vec<_>>>() {
        Some(v) => Ok(Expr::List(v.into())),
        None => invalid(spec),
      }
    }
    Some(n) => match pick(n) {
      Some(s) => Ok(s),
      None => invalid(n),
    },
  }
}

/// The picture a visual host draws for an `Image3D` volume (see
/// [`image3d_rendering`]), as an `Image`.
pub fn image3d_projection_image(e: &Expr) -> Option<Expr> {
  let (width, height, channels, data) = image3d_rendering(e)?;
  Some(Expr::Image {
    color_space: None,
    display_size: None,
    width,
    height,
    channels,
    data: Arc::new(data),
    image_type: ImageType::Real32,
  })
}

/// Whether [`image3d_rendering`] can draw `e`: a stack of equally sized
/// images or a volume given by its rank-3/rank-4 data.
pub fn image3d_is_renderable(e: &Expr) -> bool {
  image_stack_info(e).is_some() || is_valid_image3d(e)
}

/// The voxels of a volume as `(width, height, depth, rgba)`: one RGBA
/// quadruple per voxel, slice by slice (first to last), row by row (top to
/// bottom). Gray volumes repeat their one channel into RGB, and a volume
/// without an alpha channel is fully opaque.
fn image3d_voxels(e: &Expr) -> Option<(usize, usize, usize, Vec<[f32; 4]>)> {
  let slices = image3d_slices(e)?;
  let (w, h) = match slices.first()? {
    Expr::Image { width, height, .. } => (*width as usize, *height as usize),
    _ => return None,
  };
  let mut voxels = Vec::with_capacity(w * h * slices.len());
  for slice in &slices {
    let Expr::Image {
      width,
      height,
      channels,
      data,
      color_space,
      ..
    } = slice
    else {
      return None;
    };
    if *width as usize != w || *height as usize != h {
      return None;
    }
    let (ch, px) = rgb_pixels(color_space.as_deref(), *channels, data);
    let ch = ch as usize;
    if ch == 0 || px.len() < w * h * ch {
      return None;
    }
    for p in px.chunks_exact(ch).take(w * h) {
      let v = |i: usize| p[i].clamp(0.0, 1.0) as f32;
      voxels.push(match ch {
        1 => [v(0), v(0), v(0), 1.0],
        2 => [v(0), v(0), v(0), v(1)],
        3 => [v(0), v(1), v(2), 1.0],
        _ => [v(0), v(1), v(2), v(3)],
      });
    }
  }
  Some((w, h, slices.len(), voxels))
}

/// The value of option `key` among the options of an `Image3D`.
fn image3d_option<'a>(opts: &'a [Expr], key: &str) -> Option<&'a Expr> {
  opts.iter().rev().find_map(|opt| match opt {
    Expr::Rule {
      pattern,
      replacement,
    }
    | Expr::RuleDelayed {
      pattern,
      replacement,
    } if matches!(pattern.as_ref(), Expr::Identifier(n) if n == key) => {
      Some(replacement.as_ref())
    }
    _ => None,
  })
}

/// `ClipRange -> {{x0, x1}, {y0, y1}, {z0, z1}}` among the options of an
/// `Image3D`: the box, in image coordinates, that is cut away from the
/// volume (`All` spans a whole axis). `None` when nothing is cut away.
fn image3d_clip_range(opts: &[Expr]) -> Option<[(f64, f64); 3]> {
  let Expr::List(axes) = image3d_option(opts, "ClipRange")? else {
    return None;
  };
  if axes.len() != 3 {
    return None;
  }
  let mut clip = [(f64::NEG_INFINITY, f64::INFINITY); 3];
  for (slot, axis) in clip.iter_mut().zip(axes.iter()) {
    match axis {
      Expr::Identifier(a) if a == "All" => {}
      Expr::List(range) if range.len() == 2 => {
        let lo = crate::functions::math_ast::try_eval_to_f64(&range[0])?;
        let hi = crate::functions::math_ast::try_eval_to_f64(&range[1])?;
        *slot = (lo.min(hi), lo.max(hi));
      }
      _ => return None,
    }
  }
  Some(clip)
}

/// Whether an option of an `Image3D` is set to `True`.
fn image3d_flag(opts: &[Expr], key: &str) -> Option<bool> {
  match image3d_option(opts, key)? {
    Expr::Identifier(b) if b == "True" => Some(true),
    Expr::Identifier(b) if b == "False" => Some(false),
    _ => None,
  }
}

/// `Method -> {"InterpolateValues" -> True}`: sample the volume smoothly
/// between voxel centers instead of drawing each voxel as a cube.
fn image3d_interpolates(opts: &[Expr]) -> bool {
  let Some(Expr::List(methods)) = image3d_option(opts, "Method") else {
    return false;
  };
  methods.iter().any(|m| match m {
    Expr::Rule {
      pattern,
      replacement,
    } => {
      matches!(pattern.as_ref(), Expr::String(s) if s == "InterpolateValues")
        && matches!(replacement.as_ref(), Expr::Identifier(b) if b == "True")
    }
    _ => false,
  })
}

/// The canvas an `Image3D` is drawn on: `ImageSize -> {w, h}` is the
/// whole canvas, `ImageSize -> w` fixes its width (the height follows the
/// picture's aspect ratio), and without one the width is the 360 points of
/// a 3D graphic.
fn image3d_canvas(opts: &[Expr], aspect: f64) -> (u32, u32) {
  let number = |e: &Expr| match e {
    Expr::Integer(n) if *n > 0 => Some(*n as f64),
    Expr::Real(f) if *f > 0.0 => Some(*f),
    _ => None,
  };
  let (w, h) = match image3d_option(opts, "ImageSize") {
    Some(Expr::List(dims)) if dims.len() == 2 => {
      match (number(&dims[0]), number(&dims[1])) {
        (Some(w), Some(h)) => (w, h),
        (Some(w), None) => (w, w * aspect),
        (None, Some(h)) => (h / aspect, h),
        (None, None) => (360.0, 360.0 * aspect),
      }
    }
    Some(Expr::List(dims)) if dims.len() == 1 => {
      let w = number(&dims[0]).unwrap_or(360.0);
      (w, w * aspect)
    }
    Some(other) => {
      let w = number(other).unwrap_or(360.0);
      (w, w * aspect)
    }
    None => (360.0, 360.0 * aspect),
  };
  // Keep the work of casting one ray per pixel bounded.
  let clamp = |v: f64| v.round().clamp(1.0, 2000.0) as u32;
  (clamp(w), clamp(h))
}

/// How an `Image3D` volume is seen: the camera of its `ViewPoint` and
/// `ViewVertical` and the canvas its box is fitted into. World coordinates
/// center the box at the origin with its longest side 1; columns run along
/// x, rows along y and slices along z.
#[derive(Clone, Copy)]
struct Image3DView {
  eye: [f64; 3],
  forward: [f64; 3],
  right: [f64; 3],
  up: [f64; 3],
  /// Half extents of the box in world units.
  half: [f64; 3],
  /// The side of one voxel in world units.
  voxel: f64,
  /// Canvas points per unit of the projection plane.
  scale: f64,
  /// The projection-plane point at the canvas center.
  center: (f64, f64),
  /// The canvas size in points.
  canvas: (u32, u32),
}

impl Image3DView {
  /// The view of a volume of `dims` = `[columns, rows, slices]` voxels.
  fn new(opts: &[Expr], dims: [usize; 3]) -> Option<Self> {
    use crate::functions::plot3d::{Camera, eval_vec3, parse_view_point};
    type V3 = [f64; 3];
    let sub = |a: V3, b: V3| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let dot = |a: V3, b: V3| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let cross = |a: V3, b: V3| {
      [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
      ]
    };
    let unit = |a: V3| {
      let l = dot(a, a).sqrt();
      [a[0] / l, a[1] / l, a[2] / l]
    };
    let n = dims.iter().copied().max()? as f64;
    if n == 0.0 {
      return None;
    }
    let half = dims.map(|k| 0.5 * k as f64 / n);

    // The eye sits at the ViewPoint; one at infinity is moved far away.
    let eye = match image3d_option(opts, "ViewPoint").map(parse_view_point) {
      Some((Some(p), true)) => unit(p).map(|c| 100.0 * c),
      Some((Some(p), false)) if dot(p, p) > 1e-12 => p,
      _ => Camera::DEFAULT_VIEW_POINT,
    };
    let forward = unit(sub([0.0; 3], eye));
    let vertical = image3d_option(opts, "ViewVertical")
      .and_then(eval_vec3)
      .unwrap_or(Camera::DEFAULT_VERTICAL);
    let mut right = cross(forward, vertical);
    if dot(right, right) < 1e-12 {
      right = cross(forward, Camera::DEFAULT_VERTICAL);
      if dot(right, right) < 1e-12 {
        right = [1.0, 0.0, 0.0];
      }
    }
    let right = unit(right);
    let up = cross(right, forward);

    // Fit the projected box (or the sphere around it) into the canvas.
    let project = |p: V3| {
      let q = sub(p, eye);
      let z = dot(q, forward);
      (dot(q, right) / z, dot(q, up) / z)
    };
    let (u0, u1, v0, v1) =
      if image3d_flag(opts, "SphericalRegion") == Some(true) {
        let radius = dot(half, half).sqrt();
        let dist = dot(eye, eye).sqrt();
        let r = radius / (dist * dist - radius * radius).max(1e-9).sqrt();
        (-r, r, -r, r)
      } else {
        let (mut u0, mut u1, mut v0, mut v1) =
          (f64::MAX, f64::MIN, f64::MAX, f64::MIN);
        for k in 0..8 {
          let corner = [
            if k & 1 == 0 { -half[0] } else { half[0] },
            if k & 2 == 0 { -half[1] } else { half[1] },
            if k & 4 == 0 { -half[2] } else { half[2] },
          ];
          let (u, v) = project(corner);
          u0 = u0.min(u);
          u1 = u1.max(u);
          v0 = v0.min(v);
          v1 = v1.max(v);
        }
        (u0, u1, v0, v1)
      };
    let (span_u, span_v) = (u1 - u0, v1 - v0);
    if !(span_u > 0.0 && span_v > 0.0) {
      return None;
    }
    let (cw, ch) = image3d_canvas(opts, span_v / span_u);
    // A small margin around the box, as a 3D graphic pads its contents.
    let margin = 0.04;
    let scale = ((cw as f64) / (span_u * (1.0 + 2.0 * margin)))
      .min((ch as f64) / (span_v * (1.0 + 2.0 * margin)));
    Some(Self {
      eye,
      forward,
      right,
      up,
      half,
      voxel: 1.0 / n,
      scale,
      center: (f64::midpoint(u0, u1), f64::midpoint(v0, v1)),
      canvas: (cw, ch),
    })
  }

  /// The canvas point (x right, y down) where image coordinates `p` (in
  /// voxels, from the left-bottom-lowest corner of the box) are seen.
  fn canvas_point(&self, p: [f64; 3]) -> (f64, f64) {
    let world = [0, 1, 2].map(|a| p[a] * self.voxel - self.half[a]);
    let q = [0, 1, 2].map(|a| world[a] - self.eye[a]);
    let dot =
      |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let z = dot(q, self.forward);
    let (u, v) = (dot(q, self.right) / z, dot(q, self.up) / z);
    (
      0.5 * f64::from(self.canvas.0) + (u - self.center.0) * self.scale,
      0.5 * f64::from(self.canvas.1) - (v - self.center.1) * self.scale,
    )
  }
}

/// Draw an `Image3D` volume the way a notebook shows it: a perspective view
/// of its box from the `ViewPoint` (default `{1.3, -2.4, 2}`, in units of
/// the box's longest side) with the `ViewVertical` pointing up, the voxels
/// composited front to back on a white background.
///
/// The volume sits in Wolfram's image coordinates: columns run along x,
/// rows from the top (largest y) down and slices from the top (largest z)
/// down, so the first slice is the top layer. Black voxels are a faint
/// dark haze (thickest where the line of sight through them is longest)
/// and a voxel is the more opaque the brighter it is, so the colored
/// parts of the volume stand out as solid blocks. `ClipRange` cuts its
/// box (in image coordinates) out of the volume, `SphericalRegion -> True`
/// fits the sphere around the box rather than the box itself into the
/// canvas, and `Method -> {"InterpolateValues" -> True}` blends between
/// voxel centers. Returns `(width, height, channels, data)` of an RGB
/// raster.
pub fn image3d_rendering(e: &Expr) -> Option<(u32, u32, u8, Vec<f64>)> {
  let Expr::FunctionCall { name, args } = e else {
    return None;
  };
  if name != "Image3D" || args.is_empty() {
    return None;
  }
  let opts = &args[1..];
  let (w, h, d, voxels) = image3d_voxels(e)?;
  if w == 0 || h == 0 || d == 0 {
    return None;
  }
  let clip = image3d_clip_range(opts);
  let interpolate = image3d_interpolates(opts);
  let view = Image3DView::new(opts, [w, h, d])?;
  let Image3DView {
    eye,
    forward,
    right,
    up,
    half,
    voxel,
    scale,
    center: (cu, cv),
    canvas: (cw, ch),
  } = view;
  let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  let unit = |a: [f64; 3]| {
    let l = dot(a, a).sqrt();
    [a[0] / l, a[1] / l, a[2] / l]
  };

  // The voxel at column `x`, row `y` (from the top) and slice `z` (from
  // the top), or `None` where the ClipRange cuts it away. Its center lies
  // at image coordinates `(x + 1/2, h - y - 1/2, d - z - 1/2)`.
  let index = |x: usize, y: usize, z: usize| (z * h + y) * w + x;
  let voxel_at = |x: usize, y: usize, z: usize| -> Option<[f32; 4]> {
    if let Some(c) = clip {
      let p = [x as f64 + 0.5, (h - y) as f64 - 0.5, (d - z) as f64 - 0.5];
      if (0..3).all(|a| p[a] >= c[a].0 && p[a] <= c[a].1) {
        return None;
      }
    }
    Some(voxels[index(x, y, z)])
  };
  // The (possibly blended) voxel at a point given in voxel units from the
  // top-left-front corner: `(column, row, slice)`.
  let sample_at = |px: f64, py: f64, pz: f64| -> Option<[f64; 4]> {
    if !interpolate {
      let (x, y, z) = (px.floor(), py.floor(), pz.floor());
      if x < 0.0 || y < 0.0 || z < 0.0 {
        return None;
      }
      let (x, y, z) = (x as usize, y as usize, z as usize);
      if x >= w || y >= h || z >= d {
        return None;
      }
      return voxel_at(x, y, z).map(|v| v.map(f64::from));
    }
    // Trilinear blending between the surrounding voxel centers; the
    // centers outside the volume or cut away count as empty.
    let corner = |c: f64, len: usize| {
      let c = (c - 0.5).clamp(0.0, (len - 1) as f64);
      let i = (c.floor() as usize).min(len.saturating_sub(2));
      (i, (c - i as f64).clamp(0.0, 1.0))
    };
    let ((x0, fx), (y0, fy), (z0, fz)) =
      (corner(px, w), corner(py, h), corner(pz, d));
    let mut acc = [0.0; 4];
    let mut total = 0.0;
    for k in 0..8 {
      let (dx, dy, dz) = (k & 1, (k >> 1) & 1, (k >> 2) & 1);
      let (x, y, z) = (x0 + dx, y0 + dy, z0 + dz);
      if x >= w || y >= h || z >= d {
        continue;
      }
      let weight = (if dx == 1 { fx } else { 1.0 - fx })
        * (if dy == 1 { fy } else { 1.0 - fy })
        * (if dz == 1 { fz } else { 1.0 - fz });
      total += weight;
      if let Some(v) = voxel_at(x, y, z) {
        for (a, c) in acc.iter_mut().zip(v) {
          *a += weight * f64::from(c);
        }
      }
    }
    (total > 0.0).then(|| acc.map(|c| c / total))
  };

  // Opacity per voxel length: a dark haze for black voxels, and nearly
  // solid for bright ones.
  let haze = 0.11;
  let glow = 2.5;
  let step = 0.5 * voxel;
  let step_in_voxels = step / voxel;

  let mut out = Vec::with_capacity(cw as usize * ch as usize * 3);
  for py in 0..ch {
    for px in 0..cw {
      let u = cu + (px as f64 + 0.5 - 0.5 * cw as f64) / scale;
      let v = cv - (py as f64 + 0.5 - 0.5 * ch as f64) / scale;
      let dir = unit([
        forward[0] + u * right[0] + v * up[0],
        forward[1] + u * right[1] + v * up[1],
        forward[2] + u * right[2] + v * up[2],
      ]);
      // Where the ray enters and leaves the box (slab test).
      let (mut t_in, mut t_out) = (0.0_f64, f64::MAX);
      for a in 0..3 {
        if dir[a].abs() < 1e-12 {
          if eye[a].abs() > half[a] {
            t_out = -1.0;
          }
          continue;
        }
        let t1 = (-half[a] - eye[a]) / dir[a];
        let t2 = (half[a] - eye[a]) / dir[a];
        t_in = t_in.max(t1.min(t2));
        t_out = t_out.min(t1.max(t2));
      }
      let mut color = [0.0_f64; 3];
      let mut alpha = 0.0_f64;
      if t_out > t_in {
        let mut t = t_in + 0.5 * step;
        while t < t_out && alpha < 0.995 {
          let p = [
            eye[0] + t * dir[0],
            eye[1] + t * dir[1],
            eye[2] + t * dir[2],
          ];
          t += step;
          // Columns run along +x; rows and slices from the top down.
          let Some([r, g, b, a]) = sample_at(
            (p[0] + half[0]) / voxel,
            (half[1] - p[1]) / voxel,
            (half[2] - p[2]) / voxel,
          ) else {
            continue;
          };
          let bright = r.max(g).max(b);
          let density = (haze + glow * bright) * a;
          let sample = 1.0 - (-density * step_in_voxels).exp();
          let weight = (1.0 - alpha) * sample;
          color[0] += weight * r;
          color[1] += weight * g;
          color[2] += weight * b;
          alpha += weight;
        }
      }
      // The white background shows through what the volume lets pass.
      for c in color {
        out.push((c + (1.0 - alpha)).clamp(0.0, 1.0));
      }
    }
  }
  Some((cw, ch, 3, out))
}

/// The axes `Axes -> True` draws over an `Image3D`'s picture, as SVG
/// elements in the canvas coordinates of [`image3d_rendering`]: each axis
/// runs along the box edge its `AxesEdge` picks (by default the one at the
/// lowest values of the other two coordinates), in image coordinates from
/// 0 to the volume's extent, with tick marks and their values pointing
/// away from the box and the `AxesLabel` beside its middle. `None` without
/// axes.
pub fn image3d_axes_svg(e: &Expr) -> Option<String> {
  let Expr::FunctionCall { name, args } = e else {
    return None;
  };
  if name != "Image3D" || args.is_empty() {
    return None;
  }
  let opts = &args[1..];
  let axes = match image3d_option(opts, "Axes")? {
    Expr::Identifier(b) if b == "True" => [true; 3],
    Expr::List(items) if items.len() == 3 => {
      let mut on = [false; 3];
      for (slot, item) in on.iter_mut().zip(items.iter()) {
        *slot = matches!(item, Expr::Identifier(b) if b == "True");
      }
      on
    }
    _ => return None,
  };
  let (w, h, d, _) = image3d_voxels(e)?;
  let dims = [w, h, d];
  let view = Image3DView::new(opts, dims)?;
  let extent = dims.map(|k| k as f64);
  // `AxesEdge -> {{y, z}, {x, z}, {x, y}}`: which end (-1 or 1) of the
  // other two coordinates each axis sits at.
  let mut edges = [[-1.0_f64; 2]; 3];
  if let Some(Expr::List(spec)) = image3d_option(opts, "AxesEdge")
    && spec.len() == 3
  {
    for (edge, item) in edges.iter_mut().zip(spec.iter()) {
      if let Expr::List(ends) = item
        && ends.len() == 2
      {
        for (slot, end) in edge.iter_mut().zip(ends.iter()) {
          if let Some(v) = crate::functions::math_ast::try_eval_to_f64(end) {
            *slot = if v > 0.0 { 1.0 } else { -1.0 };
          }
        }
      }
    }
  }
  let labels: Vec<Option<String>> = match image3d_option(opts, "AxesLabel") {
    Some(Expr::List(items)) if items.len() == 3 => items
      .iter()
      .map(|item| match item {
        Expr::String(s) => Some(s.clone()),
        Expr::Identifier(s) if s == "None" => None,
        other => Some(crate::syntax::expr_to_string(other)),
      })
      .collect(),
    _ => vec![None; 3],
  };
  let center = view.canvas_point(extent.map(|e| 0.5 * e));
  let fmt = |v: f64| {
    if (v - v.round()).abs() < 1e-9 {
      format!("{}", v.round() as i64)
    } else {
      format!("{v}")
    }
  };
  let gray = "#666666";
  let mut out = String::new();
  for axis in (0..3).filter(|&a| axes[a]) {
    let others: Vec<usize> = (0..3).filter(|&b| b != axis).collect();
    let point = |t: f64| {
      let mut p = [0.0; 3];
      p[axis] = t;
      for (k, &b) in others.iter().enumerate() {
        p[b] = if edges[axis][k] > 0.0 { extent[b] } else { 0.0 };
      }
      view.canvas_point(p)
    };
    let (a0, a1) = (point(0.0), point(extent[axis]));
    out.push_str(&format!(
      "<line x1='{:.2}' y1='{:.2}' x2='{:.2}' y2='{:.2}' stroke='{gray}' \
       stroke-width='0.6'/>",
      a0.0, a0.1, a1.0, a1.1
    ));
    // Ticks and labels point away from the box's center on screen.
    let mid = point(0.5 * extent[axis]);
    let (ox, oy) = (mid.0 - center.0, mid.1 - center.1);
    let len = ox.hypot(oy).max(1e-9);
    let (ox, oy) = (ox / len, oy / len);
    for v in crate::functions::plot3d::tick_values(0.0, extent[axis]) {
      let (x, y) = point(v);
      out.push_str(&format!(
        "<line x1='{x:.2}' y1='{y:.2}' x2='{:.2}' y2='{:.2}' \
         stroke='{gray}' stroke-width='0.6'/>",
        x + 4.0 * ox,
        y + 4.0 * oy
      ));
      out.push_str(&format!(
        "<text x='{:.2}' y='{:.2}' font-family='sans-serif' font-size='10' \
         text-anchor='middle' dominant-baseline='middle' fill='#000000'>{}</text>",
        x + 11.0 * ox,
        y + 11.0 * oy,
        fmt(v)
      ));
    }
    if let Some(label) = &labels[axis] {
      out.push_str(&format!(
        "<text x='{:.2}' y='{:.2}' font-family='sans-serif' font-size='11' \
         font-style='italic' text-anchor='middle' \
         dominant-baseline='middle' fill='{gray}'>{}</text>",
        mid.0 + 24.0 * ox,
        mid.1 + 24.0 * oy,
        crate::functions::graphics::svg_escape(label)
      ));
    }
  }
  Some(out)
}

/// An `Image3D`'s picture as SVG: the volume rendering of
/// [`image3d_rendering`] with its axes (see [`image3d_axes_svg`]) drawn
/// over it. `None` when the volume cannot be drawn.
pub fn image3d_display_svg(e: &Expr) -> Option<String> {
  let (width, height, channels, data) = image3d_rendering(e)?;
  let svg = image_to_html_img(width, height, channels, &data, None);
  Some(match image3d_axes_svg(e) {
    Some(axes) => match svg.rfind("</svg>") {
      Some(end) => format!("{}{axes}</svg>", &svg[..end]),
      None => svg,
    },
    None => svg,
  })
}

/// Image3D[arg] is a valid Image when `arg` is a rank-3 or rank-4 nested
/// list, or a NumericArray of rank 3 or 4. Image3D itself isn't fully
/// implemented, but ImageQ can still classify it correctly.
fn is_valid_image3d(e: &Expr) -> bool {
  let Expr::FunctionCall { name, args } = e else {
    return false;
  };
  if name != "Image3D" || args.is_empty() {
    return false;
  }
  if image_stack_info(e).is_some() {
    return true;
  }
  let inner = match &args[0] {
    Expr::FunctionCall {
      name: na_name,
      args: na_args,
    } if na_name == "NumericArray" && !na_args.is_empty() => &na_args[0],
    other => other,
  };
  let rank = nested_list_rank(inner);
  matches!(rank, Some(3 | 4))
}

/// Depth of a regular nested list (the innermost elements must be
/// scalars). Returns `None` if rows have inconsistent shape.
fn nested_list_rank(e: &Expr) -> Option<usize> {
  match e {
    Expr::List(items) if !items.is_empty() => {
      let first = nested_list_rank(&items[0])?;
      for it in items.iter().skip(1) {
        if nested_list_rank(it)? != first {
          return None;
        }
      }
      Some(first + 1)
    }
    Expr::List(_) => None,
    Expr::Integer(_)
    | Expr::BigInteger(_)
    | Expr::Real(_)
    | Expr::BigFloat(_, _) => Some(0),
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      Some(0)
    }
    _ => None,
  }
}

/// ImageDimensions[img] — {width, height} for 2D, {width, height, depth}
/// for Image3D. Image3D[arg] is accepted when `arg` is a rank-3 or
/// rank-4 nested list (or NumericArray of the same).
pub fn image_dimensions_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "ImageDimensions expects exactly 1 argument".into(),
    ));
  }
  if let Expr::Image { width, height, .. } = &args[0] {
    return Ok(Expr::List(
      vec![
        Expr::Integer(*width as i128),
        Expr::Integer(*height as i128),
      ]
      .into(),
    ));
  }
  if let Some(dims) = image3d_dimensions(&args[0]) {
    return Ok(Expr::List(
      dims
        .into_iter()
        .map(Expr::Integer)
        .collect::<Vec<_>>()
        .into(),
    ));
  }
  // Match wolframscript: emit ImageDimensions::imginv before
  // returning the unevaluated call.
  crate::emit_message(&crate::syntax::format_message_with_expr(
    "ImageDimensions::imginv: Expecting an image or graphics instead of ",
    &args[0],
    ".",
  ));
  Ok(unevaluated("ImageDimensions", args))
}

/// Extract `{width, height, depth}` for a valid Image3D[arg]. Returns
/// None if `arg` isn't a rank-3 or rank-4 nested list (peeling through
/// a NumericArray wrapper).
fn image3d_dimensions(e: &Expr) -> Option<Vec<i128>> {
  if let Some((dims, _, _)) = image_stack_info(e) {
    return Some(dims);
  }
  let Expr::FunctionCall { name, args } = e else {
    return None;
  };
  if name != "Image3D" || args.is_empty() {
    return None;
  }
  let inner = match &args[0] {
    Expr::FunctionCall {
      name: na_name,
      args: na_args,
    } if na_name == "NumericArray" && !na_args.is_empty() => &na_args[0],
    other => other,
  };
  let rank = nested_list_rank(inner)?;
  if rank != 3 && rank != 4 {
    return None;
  }
  let depth = list_len(inner)?;
  let slice = list_first(inner)?;
  let height = list_len(slice)?;
  let row = list_first(slice)?;
  let width = list_len(row)?;
  Some(vec![width as i128, height as i128, depth as i128])
}

fn list_len(e: &Expr) -> Option<usize> {
  match e {
    Expr::List(items) => Some(items.len()),
    _ => None,
  }
}

fn list_first(e: &Expr) -> Option<&Expr> {
  match e {
    Expr::List(items) if !items.is_empty() => Some(&items[0]),
    _ => None,
  }
}

/// ImageAspectRatio[img] - height/width as an exact rational when possible.
pub fn image_aspect_ratio_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "ImageAspectRatio expects exactly 1 argument".into(),
    ));
  }
  fn ratio(h: i128, w: i128) -> Expr {
    let (num, den) = rat_reduce(h, w);
    if den == 1 {
      Expr::Integer(num)
    } else {
      call("Rational", vec![Expr::Integer(num), Expr::Integer(den)])
    }
  }
  if let Expr::Image { width, height, .. } = &args[0] {
    let (w, h) = (*width as i128, *height as i128);
    if w == 0 {
      return Ok(unevaluated("ImageAspectRatio", args));
    }
    return Ok(ratio(h, w));
  }
  if let Some(dims) = image3d_dimensions(&args[0])
    && let [w, h, _] = dims.as_slice()
    && *w != 0
  {
    return Ok(ratio(*h, *w));
  }
  crate::emit_message(&crate::syntax::format_message_with_expr(
    "ImageAspectRatio::imginv: Expecting an image or graphics instead of ",
    &args[0],
    ".",
  ));
  Ok(unevaluated("ImageAspectRatio", args))
}

/// ImageChannels[img] — channel count (1/3/4 for 2D, derived from the
/// Image3D rank for 3D: rank-3 → 1, rank-4 → innermost length).
pub fn image_channels_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "ImageChannels expects exactly 1 argument".into(),
    ));
  }
  if let Expr::Image { channels, .. } = &args[0] {
    return Ok(Expr::Integer(*channels as i128));
  }
  if let Some(ch) = image3d_channels(&args[0]) {
    return Ok(Expr::Integer(ch as i128));
  }
  crate::emit_message(&crate::syntax::format_message_with_expr(
    "ImageChannels::imginv: Expecting an image or graphics instead of ",
    &args[0],
    ".",
  ));
  Ok(unevaluated("ImageChannels", args))
}

/// Channel count for a valid Image3D[arg]; None for invalid shapes.
fn image3d_channels(e: &Expr) -> Option<usize> {
  if let Some((_, ch, _)) = image_stack_info(e) {
    return Some(ch);
  }
  let Expr::FunctionCall { name, args } = e else {
    return None;
  };
  if name != "Image3D" || args.is_empty() {
    return None;
  }
  let inner = match &args[0] {
    Expr::FunctionCall {
      name: na_name,
      args: na_args,
    } if na_name == "NumericArray" && !na_args.is_empty() => &na_args[0],
    other => other,
  };
  let rank = nested_list_rank(inner)?;
  match rank {
    3 => Some(1),
    4 => {
      // Innermost length: list at depth 0, 1, 2, 3 — depth-3 element is
      // the per-pixel channel vector.
      let l1 = list_first(inner)?;
      let l2 = list_first(l1)?;
      let l3 = list_first(l2)?;
      list_len(l3)
    }
    _ => None,
  }
}

/// ImageType[img] - "Byte", "Bit16", "Real32", "Real64"
pub fn image_type_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "ImageType expects exactly 1 argument".into(),
    ));
  }
  let type_to_str = |t: &ImageType| -> &'static str {
    match t {
      ImageType::Bit => "Bit",
      ImageType::Byte => "Byte",
      ImageType::Bit16 => "Bit16",
      ImageType::Real32 => "Real32",
      ImageType::Real64 => "Real64",
    }
  };
  if let Expr::Image { image_type, .. } = &args[0] {
    return Ok(str_expr(type_to_str(image_type)));
  }
  if let Some(t) = image3d_type(&args[0]) {
    return Ok(str_expr(type_to_str(&t)));
  }
  crate::emit_message(&crate::syntax::format_message_with_expr(
    "ImageType::imginv: Expecting an image or graphics instead of ",
    &args[0],
    ".",
  ));
  Ok(unevaluated("ImageType", args))
}

/// Resolve the underlying type tag for a valid Image3D[arg]. Defaults
/// to Real32 if there's no NumericArray wrapper.
fn image3d_type(e: &Expr) -> Option<ImageType> {
  if let Some((_, _, t)) = image_stack_info(e) {
    return Some(t);
  }
  let Expr::FunctionCall { name, args } = e else {
    return None;
  };
  if name != "Image3D" || args.is_empty() {
    return None;
  }
  let (inner, type_tag) = match &args[0] {
    Expr::FunctionCall {
      name: na_name,
      args: na_args,
    } if na_name == "NumericArray" && !na_args.is_empty() => {
      let tag = na_args.get(1).and_then(|t| match t {
        Expr::String(s) | Expr::Identifier(s) => Some(s.as_str()),
        _ => None,
      });
      (&na_args[0], tag)
    }
    other => (other, None),
  };
  let rank = nested_list_rank(inner)?;
  if rank != 3 && rank != 4 {
    return None;
  }
  // `Image3D[data, "Byte"]`: a positional type wins over the array's.
  let type_tag = match args.get(1) {
    Some(Expr::String(t)) => Some(t.as_str()),
    _ => type_tag,
  };
  Some(match type_tag {
    Some("Byte" | "UnsignedInteger8") => ImageType::Byte,
    Some("Bit") => ImageType::Bit,
    Some("Bit16" | "UnsignedInteger16") => ImageType::Bit16,
    Some("Real64") => ImageType::Real64,
    _ => ImageType::Real32,
  })
}

/// ImageData[img] - Extract pixel values as nested List
pub fn image_data_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.is_empty() || args.len() > 2 {
    return Err(InterpreterError::EvaluationError(
      "ImageData expects 1 or 2 arguments".into(),
    ));
  }
  let coerced;
  let args: &[Expr] = if !matches!(&args[0], Expr::Image { .. })
    && let Some(img) = coerce_graphics_to_image(&args[0])
  {
    let mut v = args.to_vec();
    v[0] = img;
    coerced = v;
    &coerced
  } else {
    args
  };
  // A volume: the data of each slice, front to back.
  if !matches!(&args[0], Expr::Image { .. })
    && let Some(slices) = image3d_slices(&args[0])
  {
    let mut out = Vec::with_capacity(slices.len());
    for slice in slices {
      let mut a = vec![slice];
      a.extend(args[1..].iter().cloned());
      out.push(image_data_ast(&a)?);
    }
    return Ok(Expr::List(out.into()));
  }
  let requested_type: Option<&str> = if args.len() == 2 {
    match &args[1] {
      Expr::String(s) => Some(s.as_str()),
      _ => None,
    }
  } else {
    None
  };
  if let Expr::Image {
    color_space: _,
    display_size: _,
    width,
    height,
    channels,
    data,
    image_type,
  } = &args[0]
  {
    let w = *width as usize;
    let h = *height as usize;
    let ch = *channels as usize;

    let expected_len = w
      .checked_mul(h)
      .and_then(|wh| wh.checked_mul(ch))
      .ok_or_else(|| {
        InterpreterError::EvaluationError(
          "ImageData: image dimensions overflow".into(),
        )
      })?;
    if data.len() < expected_len {
      return Err(InterpreterError::EvaluationError(
        "ImageData: image data buffer is too small for the given dimensions"
          .into(),
      ));
    }

    // Convert values to the appropriate precision.
    // - Explicit 2nd-arg "Bit"/"Byte"/"Bit16"/"Real"/"Real32"/"Real64"
    //   overrides the image's internal type.
    // - Bit images (from Binarize) return integers 0 and 1.
    // - Real32 images store f64 internally but output f32-precision values.
    let to_expr = |v: f64| -> Expr {
      if let Some(t) = requested_type {
        return match t {
          "Bit" => Expr::Integer(v.round().clamp(0.0, 1.0) as i128),
          "Byte" => {
            Expr::Integer((v * 255.0).round().clamp(0.0, 255.0) as i128)
          }
          "Bit16" => {
            Expr::Integer((v * 65535.0).round().clamp(0.0, 65535.0) as i128)
          }
          "Real32" => Expr::Real((v as f32) as f64),
          _ => Expr::Real(v),
        };
      }
      match image_type {
        ImageType::Bit => Expr::Integer(v.round() as i128),
        ImageType::Real32 => Expr::Real((v as f32) as f64),
        _ => Expr::Real(v),
      }
    };

    let mut rows = Vec::with_capacity(h);
    for y in 0..h {
      if ch == 1 {
        // Grayscale: {{v, v, ...}, ...}
        let row: Vec<Expr> = (0..w).map(|x| to_expr(data[y * w + x])).collect();
        rows.push(Expr::List(row.into()));
      } else {
        // Color: {{{r, g, b}, ...}, ...}
        let row: Vec<Expr> = (0..w)
          .map(|x| {
            let base = (y * w + x) * ch;
            Expr::List((0..ch).map(|c| to_expr(data[base + c])).collect())
          })
          .collect();
        rows.push(Expr::List(row.into()));
      }
    }

    Ok(Expr::List(rows.into()))
  } else {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "ImageData::imginv: Expecting an image or graphics instead of ",
      &args[0],
      ".",
    ));
    Ok(unevaluated("ImageData", args))
  }
}

/// PixelValuePositions[img, val] / PixelValuePositions[img, val, tol]
///
/// Return the `{x, y}` coordinates of every grayscale pixel whose value
/// equals `val` (within `tol`, default 0). Wolfram uses bottom-left
/// origin so `y` is `1` for the bottom-most row, `h` for the top.
/// Iteration order is top-down, left-to-right within each row, matching
/// wolframscript:
///
///   `PixelValuePositions[Image[{{0, 1}, {1, 0}, {1, 1}}], 1]`
///     →  `{{2, 3}, {1, 2}, {1, 1}, {2, 1}}`
pub fn pixel_value_positions_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  if args.len() < 2 || args.len() > 3 {
    return Err(InterpreterError::EvaluationError(
      "PixelValuePositions expects 2 or 3 arguments".into(),
    ));
  }
  // wolframscript validates the image argument first and emits `imginv`
  // before inspecting the target value.
  let Expr::Image {
    width,
    height,
    channels,
    data,
    ..
  } = &args[0]
  else {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "PixelValuePositions::imginv: Expecting an image or graphics instead of ",
      &args[0],
      ".",
    ));
    return Ok(unevaluated("PixelValuePositions", args));
  };

  let ch = *channels as usize;

  // Parse the target value: scalar for grayscale, list for multi-channel.
  let target: Vec<f64> = match &args[1] {
    Expr::List(items) => {
      let mut vs = Vec::with_capacity(items.len());
      for it in items {
        match crate::functions::math_ast::try_eval_to_f64(it) {
          Some(v) => vs.push(v),
          None => {
            return Ok(unevaluated("PixelValuePositions", args));
          }
        }
      }
      vs
    }
    other => match crate::functions::math_ast::try_eval_to_f64(other) {
      Some(v) => vec![v],
      None => {
        return Ok(unevaluated("PixelValuePositions", args));
      }
    },
  };

  // Target rank must match channel count.
  if target.len() != ch {
    return Ok(Expr::List(Vec::new().into()));
  }

  let tol = if args.len() == 3 {
    match crate::functions::math_ast::try_eval_to_f64(&args[2]) {
      Some(v) => v,
      None => {
        return Ok(unevaluated("PixelValuePositions", args));
      }
    }
  } else {
    0.0
  };

  let w = *width as usize;
  let h = *height as usize;
  let mut positions: Vec<Expr> = Vec::new();
  for y in 0..h {
    for x in 0..w {
      let base = (y * w + x) * ch;
      // L∞ (Chebyshev) distance: max channel-wise absolute difference.
      let max_diff = (0..ch)
        .map(|c| (data[base + c] - target[c]).abs())
        .fold(0.0_f64, f64::max);
      if max_diff <= tol {
        // Wolfram coords: x' = x+1, y' = h - y (bottom-left origin).
        positions.push(Expr::List(
          vec![
            Expr::Integer((x + 1) as i128),
            Expr::Integer((h - y) as i128),
          ]
          .into(),
        ));
      }
    }
  }
  Ok(Expr::List(positions.into()))
}

/// ImageColorSpace[img] - "Grayscale" or "RGB"
pub fn image_color_space_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "ImageColorSpace expects exactly 1 argument".into(),
    ));
  }
  // wolframscript treats both Image and Image3D as valid inputs and
  // returns Automatic when no explicit color space is set on the
  // image (the common case for inputs built from raw NumericArrays).
  if let Expr::Image { color_space, .. } = &args[0] {
    return Ok(match color_space {
      Some("Automatic") | None => id_expr("Automatic"),
      Some(cs) => str_expr(cs),
    });
  }
  if is_valid_image3d(&args[0]) {
    // An explicit ColorSpace option, else the slices' color space.
    if let Expr::FunctionCall { args: a, .. } = &args[0] {
      for opt in a.iter().skip(1) {
        if let Expr::Rule {
          pattern,
          replacement,
        } = opt
          && matches!(pattern.as_ref(), Expr::Identifier(n) if n == "ColorSpace")
        {
          return Ok(replacement.as_ref().clone());
        }
      }
    }
    if image_stack_info(&args[0]).is_some()
      && let Some(Expr::Image {
        color_space: Some(cs),
        ..
      }) = image3d_slices(&args[0]).and_then(|s| s.into_iter().next())
    {
      return Ok(str_expr(cs));
    }
    return Ok(id_expr("Automatic"));
  }
  // Matches wolframscript: emit ImageColorSpace::imginv and return
  // unevaluated instead of erroring out.
  crate::emit_message(&crate::syntax::format_message_with_expr(
    "ImageColorSpace::imginv: Expecting an image or graphics instead of ",
    &args[0],
    ".",
  ));
  Ok(unevaluated("ImageColorSpace", args))
}

// ─── Processing functions (Phase 2) ────────────────────────────────────────

/// ColorNegate[img] - Each value v → 1-v (alpha unchanged)
pub fn color_negate_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "ColorNegate expects exactly 1 argument".into(),
    ));
  }
  match &args[0] {
    Expr::Image {
      color_space: _,
      display_size: _,
      width,
      height,
      channels,
      data,
      image_type,
    } => {
      let ch = *channels as usize;
      let is_real32 = matches!(image_type, ImageType::Real32);
      // For Real32 images, perform the negation in f32 so the result
      // matches wolframscript's f32 image arithmetic. Other types do
      // the subtraction in f64 directly.
      let negate = |v: f64| -> f64 {
        if is_real32 {
          (1.0_f32 - v as f32) as f64
        } else {
          1.0 - v
        }
      };
      let mut new_data = Vec::with_capacity(data.len());
      if ch == 4 {
        // RGBA: negate R,G,B but keep alpha
        for i in 0..data.len() {
          if i % 4 == 3 {
            new_data.push(data[i]); // alpha unchanged
          } else {
            new_data.push(negate(data[i]));
          }
        }
      } else {
        for v in data.iter() {
          new_data.push(negate(*v));
        }
      }

      Ok(Expr::Image {
        color_space: None,
        display_size: None,
        width: *width,
        height: *height,
        channels: *channels,
        data: Arc::new(new_data),
        image_type: *image_type,
      })
    }
    Expr::FunctionCall { name, args: cargs } if name == "RGBColor" => {
      // RGBColor[r, g, b] → RGBColor[1-r, 1-g, 1-b]
      // RGBColor[r, g, b, a] → RGBColor[1-r, 1-g, 1-b, a]
      fn negate_component(e: &Expr) -> Result<Expr, InterpreterError> {
        // ColorNegate numericizes components: an exact 1 negates to the
        // machine real `0.`, matching wolframscript's RGBColor[0., 1., 1.].
        if let Expr::Real(r) = e {
          Ok(Expr::Real(1.0 - r))
        } else {
          let v = expr_to_f64(e)?;
          Ok(Expr::Real(1.0 - v))
        }
      }
      match cargs.len() {
        3 => Ok(call(
          "RGBColor",
          vec![
            negate_component(&cargs[0])?,
            negate_component(&cargs[1])?,
            negate_component(&cargs[2])?,
          ],
        )),
        4 => Ok(call(
          "RGBColor",
          vec![
            negate_component(&cargs[0])?,
            negate_component(&cargs[1])?,
            negate_component(&cargs[2])?,
            cargs[3].clone(),
          ],
        )),
        _ => Err(InterpreterError::EvaluationError(
          "ColorNegate: RGBColor must have 3 or 4 arguments".into(),
        )),
      }
    }
    Expr::FunctionCall { name, args: cargs } if name == "GrayLevel" => {
      // GrayLevel[v] → GrayLevel[1-v], alpha preserved if present
      fn negate_component(e: &Expr) -> Result<Expr, InterpreterError> {
        // ColorNegate numericizes components: an exact 1 negates to the
        // machine real `0.`, matching wolframscript's RGBColor[0., 1., 1.].
        if let Expr::Real(r) = e {
          Ok(Expr::Real(1.0 - r))
        } else {
          let v = expr_to_f64(e)?;
          Ok(Expr::Real(1.0 - v))
        }
      }
      match cargs.len() {
        1 => Ok(call1("GrayLevel", negate_component(&cargs[0])?)),
        2 => Ok(call(
          "GrayLevel",
          vec![negate_component(&cargs[0])?, cargs[1].clone()],
        )),
        _ => Err(InterpreterError::EvaluationError(
          "ColorNegate: GrayLevel must have 1 or 2 arguments".into(),
        )),
      }
    }
    // Hue and CMYKColor negate via RGB but stay in their own color space:
    // negate the RGB components, then convert back. (Lighter/Darker, by
    // contrast, return RGBColor.)
    Expr::FunctionCall { name, args: cargs }
      if (name == "Hue"
        && (cargs.len() == 1 || cargs.len() == 3 || cargs.len() == 4))
        || (name == "CMYKColor" && (cargs.len() == 4 || cargs.len() == 5)) =>
    {
      let Some((r, g, b, alpha)) = color_directive_to_rgb(&args[0]) else {
        // Symbolic components: leave unevaluated.
        return Ok(unevaluated("ColorNegate", args));
      };
      let (nr, ng, nb) = (1.0 - r, 1.0 - g, 1.0 - b);
      let mut out = if name == "Hue" {
        let (h, s, v) = rgb_to_hsv(nr, ng, nb);
        vec![Expr::Real(h), Expr::Real(s), Expr::Real(v)]
      } else {
        let (c, m, y, k) = rgb_to_cmyk(nr, ng, nb);
        vec![Expr::Real(c), Expr::Real(m), Expr::Real(y), Expr::Real(k)]
      };
      if let Some(a) = alpha {
        out.push(Expr::Real(a));
      }
      Ok(Expr::FunctionCall {
        name: name.clone(),
        args: out.into(),
      })
    }
    other => {
      // Match wolframscript: when the argument isn't a valid
      // image / color directive, emit `ColorNegate::imginv` and
      // return the call unevaluated instead of throwing a fatal
      // evaluator error. wolframscript prints
      // `<v> should be a valid image, a color directive or a
      // list of such objects.` on `ColorNegate[$Failed]`.
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "ColorNegate::imginv: ",
        other,
        " should be a valid image, a color directive or a list of such objects.",
      ));
      Ok(unevaluated("ColorNegate", args))
    }
  }
}

/// Binarize[img], Binarize[img, threshold] or Binarize[img, Method -> m]
///
/// `threshold` is a number (strict `>`), a pair `{t1, t2}` (inclusive range)
/// or a function applied to each pixel value that returns `True` / `False`.
/// `Method` selects an automatic threshold: `"Cluster"`, `"Mean"`,
/// `"Median"`, `"Entropy"`, `"MinimumError"` or `{"BlackFraction", f}`.
pub fn binarize_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.is_empty() || args.len() > 3 {
    return Err(InterpreterError::EvaluationError(
      "Binarize expects 1 to 3 arguments".into(),
    ));
  }

  // wolframscript validates the image before the threshold, so a chain
  // like `Binarize[img, Out[0]]` (where `img` is undefined) emits
  // Binarize::imginv rather than choking on the non-numeric threshold.
  if !matches!(&args[0], Expr::Image { .. }) {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "Binarize::imginv: Expecting an image or graphics instead of ",
      &args[0],
      ".",
    ));
    return Ok(unevaluated("Binarize", args));
  }

  // Without an explicit threshold or `Method`, the threshold is chosen
  // automatically by Otsu's cluster variance maximization, exactly like
  // `Method -> "Cluster"`.
  enum Threshold<'a> {
    Single(f64),
    Range(f64, f64),
    Function(&'a Expr),
    Method(BinarizeMethod),
  }
  let (options, positional): (Vec<&Expr>, Vec<&Expr>) = args[1..]
    .iter()
    .partition(|a| matches!(a, Expr::Rule { .. }));
  if positional.len() > 1 {
    return Ok(unevaluated("Binarize", args));
  }
  let method = options.iter().find_map(|opt| match opt {
    Expr::Rule {
      pattern,
      replacement,
    } if matches!(pattern.as_ref(), Expr::Identifier(n) if n == "Method") => {
      Some(replacement.as_ref())
    }
    _ => None,
  });
  let threshold = match positional.first() {
    None => match method {
      None => Threshold::Method(BinarizeMethod::Cluster),
      Some(m) => match BinarizeMethod::parse(m) {
        Some(m) => Threshold::Method(m),
        None => return Ok(unevaluated("Binarize", args)),
      },
    },
    Some(Expr::List(items)) if items.len() == 2 => {
      Threshold::Range(expr_to_f64(&items[0])?, expr_to_f64(&items[1])?)
    }
    Some(f @ (Expr::Function { .. } | Expr::NamedFunction { .. })) => {
      Threshold::Function(f)
    }
    Some(t) => Threshold::Single(expr_to_f64(t)?),
  };
  match &args[0] {
    Expr::Image {
      width,
      height,
      channels,
      data,
      image_type,
      ..
    } => {
      let ch = *channels as usize;
      let w = *width as usize;
      let h = *height as usize;

      // An integer image converts to a grayscale image of the same type:
      // the luminance is weighted on the raw channel levels and rounded to
      // the nearest level.
      let max_level = match image_type {
        ImageType::Byte => Some(255.0),
        ImageType::Bit16 => Some(65535.0),
        _ => None,
      };
      // If color, convert to grayscale first for comparison, output is 1-channel
      let lums: Vec<f64> = (0..w * h)
        .map(|i| {
          if ch == 1 {
            return data[i];
          }
          let base = i * ch;
          // Luminance: 0.299*R + 0.587*G + 0.114*B
          let luminance =
            |r: f64, g: f64, b: f64| 0.299 * r + 0.587 * g + 0.114 * b;
          let [r, g, b] = [data[base], data[base + 1], data[base + 2]];
          match max_level {
            Some(m) => {
              let level = |v: f64| (v * m).round();
              luminance(level(r), level(g), level(b)).round() / m
            }
            None => luminance(r, g, b),
          }
        })
        .collect();
      let method_threshold = match &threshold {
        // The cluster method is FindThreshold's default, which bins an
        // integer image on its raw levels.
        Threshold::Method(BinarizeMethod::Cluster) => {
          crate::functions::math_ast::try_eval_to_f64(&find_threshold_value(
            data,
            ch,
            *image_type,
          ))
          .unwrap_or(1.0)
        }
        Threshold::Method(m) => m.threshold(&lums),
        _ => 0.5,
      };
      let mut new_data = Vec::with_capacity(w * h);
      for (i, &lum) in lums.iter().enumerate() {
        let bit = match &threshold {
          Threshold::Single(t) => lum > *t,
          Threshold::Range(t1, t2) => lum >= *t1 && lum <= *t2,
          // Compare an integer image on its raw levels so a threshold
          // computed as `k * (1/255)` and a level `k/255` stay equal.
          Threshold::Method(_) => match max_level {
            Some(m) => (lum * m).round() > (method_threshold * m).round(),
            None => lum > method_threshold,
          },
          Threshold::Function(f) => {
            // The function sees the pixel value: a number for a
            // single-channel image, otherwise the color channels.
            let pixel = if ch == 1 {
              Expr::Real(data[i])
            } else {
              let base = i * ch;
              Expr::List(
                data[base..base + ch.min(3)]
                  .iter()
                  .map(|v| Expr::Real(*v))
                  .collect(),
              )
            };
            let result =
              crate::evaluator::function_application::apply_function_to_arg(
                f, &pixel,
              )?;
            matches!(&result, Expr::Identifier(n) if n == "True")
          }
        };
        new_data.push(if bit { 1.0 } else { 0.0 });
      }

      Ok(Expr::Image {
        color_space: None,
        display_size: None,
        width: *width,
        height: *height,
        channels: 1,
        data: Arc::new(new_data),
        image_type: ImageType::Bit,
      })
    }
    _ => Err(InterpreterError::EvaluationError(
      "Binarize: first argument is not an Image".into(),
    )),
  }
}

/// The automatic threshold selectors `Binarize` accepts as `Method`.
enum BinarizeMethod {
  Cluster,
  Mean,
  Median,
  Entropy,
  MinimumError,
  BlackFraction(f64),
}

impl BinarizeMethod {
  fn parse(spec: &Expr) -> Option<Self> {
    match spec {
      Expr::String(s) => match s.as_str() {
        "Cluster" => Some(Self::Cluster),
        "Mean" => Some(Self::Mean),
        "Median" => Some(Self::Median),
        "Entropy" => Some(Self::Entropy),
        "MinimumError" => Some(Self::MinimumError),
        _ => None,
      },
      Expr::List(items) if items.len() == 2 => match (&items[0], &items[1]) {
        (Expr::String(s), f) if s == "BlackFraction" => {
          let f = expr_to_f64(f).ok()?;
          (0.0..=1.0).contains(&f).then_some(Self::BlackFraction(f))
        }
        _ => None,
      },
      _ => None,
    }
  }

  /// The gray level at or below which pixels become black.
  fn threshold(&self, values: &[f64]) -> f64 {
    if values.is_empty() {
      return 0.5;
    }
    let sorted = || {
      let mut sorted = values.to_vec();
      sorted.sort_by(f64::total_cmp);
      sorted
    };
    match self {
      Self::Cluster => cluster_variance_threshold(values),
      Self::Mean => values.iter().sum::<f64>() / values.len() as f64,
      Self::Median => sorted()[values.len() / 2],
      Self::BlackFraction(f) => {
        let black = (f * values.len() as f64).round() as usize;
        match black {
          0 => -1.0,
          n if n >= values.len() => 2.0,
          n => sorted()[n - 1],
        }
      }
      Self::Entropy | Self::MinimumError => {
        let histogram = gray_histogram(values);
        let bin = if matches!(self, Self::Entropy) {
          max_entropy_bin(&histogram)
        } else {
          minimum_error_bin(&histogram)
        };
        (bin as f64 + 1.0) / histogram.len() as f64
      }
    }
  }
}

/// A 256-bin histogram of values in `[0, 1]`, normalized to sum to 1.
fn gray_histogram(values: &[f64]) -> Vec<f64> {
  const BINS: usize = 256;
  let mut histogram = vec![0.0; BINS];
  for &v in values {
    let bin = ((v.clamp(0.0, 1.0) * BINS as f64) as usize).min(BINS - 1);
    histogram[bin] += 1.0;
  }
  let total = values.len() as f64;
  for c in &mut histogram {
    *c /= total;
  }
  histogram
}

/// Kapur's method: the split maximizing the summed entropy of the two
/// classes. Returns the last bin that is black.
fn max_entropy_bin(histogram: &[f64]) -> usize {
  let entropy = |range: std::ops::Range<usize>| -> f64 {
    let mass: f64 = histogram[range.clone()].iter().sum();
    if mass <= 0.0 {
      return 0.0;
    }
    -histogram[range]
      .iter()
      .filter(|&&p| p > 0.0)
      .map(|&p| (p / mass) * (p / mass).ln())
      .sum::<f64>()
  };
  (0..histogram.len() - 1)
    .map(|t| (t, entropy(0..t + 1) + entropy(t + 1..histogram.len())))
    .max_by(|a, b| a.1.total_cmp(&b.1))
    .map_or(histogram.len() / 2, |(t, _)| t)
}

/// Kittler–Illingworth minimum error thresholding: fit two Gaussians to
/// the classes either side of each split and minimize the criterion.
/// Returns the last bin that is black.
fn minimum_error_bin(histogram: &[f64]) -> usize {
  let stats = |range: std::ops::Range<usize>| -> Option<(f64, f64)> {
    let mass: f64 = histogram[range.clone()].iter().sum();
    if mass <= 0.0 {
      return None;
    }
    let mean =
      range.clone().map(|i| i as f64 * histogram[i]).sum::<f64>() / mass;
    let var = range
      .map(|i| (i as f64 - mean).powi(2) * histogram[i])
      .sum::<f64>()
      / mass;
    Some((mass, var.max(1e-9)))
  };
  (0..histogram.len() - 1)
    .filter_map(|t| {
      let (p1, v1) = stats(0..t + 1)?;
      let (p2, v2) = stats(t + 1..histogram.len())?;
      let j = 1.0 + 2.0 * (p1 * v1.sqrt().ln() + p2 * v2.sqrt().ln())
        - 2.0 * (p1 * p1.ln() + p2 * p2.ln());
      Some((t, j))
    })
    .min_by(|a, b| a.1.total_cmp(&b.1))
    .map_or(histogram.len() / 2, |(t, _)| t)
}

/// Blur[image] / Blur[image, r] — blur an image over pixel radius `r`
/// (default 2). This is exactly `GaussianFilter[image, r]` with the
/// standard deviation left at its default `r/2`, so the kernel and the
/// convolution are shared with `GaussianFilter` rather than duplicated.
/// `Blur` differs in its radius specification, which may be a pair
/// `{r_rows, r_columns}`, in capping that radius at half the image (see
/// `blur_radius_axes`), and in keeping an integer image integral.
pub fn blur_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.is_empty() || args.len() > 2 {
    return Err(InterpreterError::EvaluationError(
      "Blur expects 1 or 2 arguments".into(),
    ));
  }
  let Some((vertical, horizontal)) = blur_radius_axes("Blur", args) else {
    return Ok(unevaluated("Blur", args));
  };
  Ok(requantize_filtered(
    gaussian_filter_image(&args[0], vertical, horizontal)
      .unwrap_or_else(|| args[0].clone()),
  ))
}

/// Sharpen[image] / Sharpen[image, r] — sharpen an image over pixel
/// radius `r` (default 2). This is the unsharp mask
/// `image + 2 (image - Blur[image, r])`, so it shares `Blur`'s kernel,
/// radius specification and half-the-image cap; only the combination
/// afterwards is its own.
pub fn sharpen_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.is_empty() || args.len() > 2 {
    return Err(InterpreterError::EvaluationError(
      "Sharpen expects 1 or 2 arguments".into(),
    ));
  }
  if let Some(volume) = sharpen_volume(args) {
    return Ok(volume);
  }
  let Some((vertical, horizontal)) = blur_radius_axes("Sharpen", args) else {
    return Ok(unevaluated("Sharpen", args));
  };
  let Some(blurred) = gaussian_filter_image(&args[0], vertical, horizontal)
  else {
    return Ok(args[0].clone());
  };
  let (
    Expr::Image {
      color_space,
      display_size: _,
      width,
      height,
      channels,
      data,
      image_type,
    },
    Expr::Image { data: blurred, .. },
  ) = (&args[0], &blurred)
  else {
    unreachable!("blur_radius_axes checked for an image")
  };
  let sharpened = data
    .iter()
    .zip(blurred.iter())
    .map(|(original, blurred)| 3.0 * original - 2.0 * blurred)
    .collect();
  Ok(requantize_filtered(Expr::Image {
    color_space: *color_space,
    display_size: None,
    width: *width,
    height: *height,
    channels: *channels,
    data: Arc::new(sharpened),
    image_type: *image_type,
  }))
}

/// ImageEffect[image, "effect"] / ImageEffect[image, {"effect", params…}] —
/// apply an image effect. The noise effects draw from the shared
/// interpreter RNG, so `SeedRandom` makes them reproducible:
///
/// - `"SaltPepperNoise"` (density `d`, default 0.05): each pixel is
///   replaced, with probability `d`, by pure black or pure white (equal
///   odds). An alpha channel is left untouched.
/// - `"GaussianNoise"` (standard deviation `σ`, default 0.1): adds
///   zero-mean Gaussian noise to every color channel. The result is *not*
///   clipped to [0, 1] — wolframscript lets a noisy real image run out of
///   the unit range, and clipping would bias the noise at both ends.
/// - `"Noise"` (amplitude `a`, default 0.1): adds zero-mean uniform noise
///   drawn from `[-a, a]` to every color channel, also unclipped.
///
/// - `"PoissonNoise"` (amount `s`, default 0.1): signal-dependent shot
///   noise. Each color channel `v` is replaced by `s·k` with
///   `k ~ Poisson(max(v, 0)/s)`, so the variance grows with brightness
///   (`s·v`) and the mean is preserved. The scale convention is unverified
///   against wolframscript (see `conformance_gaps.md`).
/// - `"Solarization"` (threshold `t`, default 0.5): color values above `t`
///   are inverted, the rest are kept.
/// - `"OilPainting"` (radius `r`, default 2): each pixel takes the mean
///   color of the most frequent intensity level in its `(2r+1)²` window.
/// - `"Charcoal"` (radius `r`, default 1): dark strokes on a white ground,
///   drawn where the intensity changes over a distance of `r` pixels.
/// - `"MotionBlur"` (radius `r`, default 5; angle `θ` in degrees, default
///   0): averages along a line of length `2r + 1` in direction `θ`.
/// - `"Comics"` (thresholds `{t1, t2}`): black-and-white rendering with
///   an ordered dither between the thresholds (see `comics_effect`).
///
/// Other effects are not implemented and return the call unevaluated.
pub fn image_effect_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  use rand::RngExt;

  if args.len() != 2 {
    return Err(InterpreterError::EvaluationError(format!(
      "ImageEffect expects 2 arguments, got {}",
      args.len()
    )));
  }
  let Expr::Image {
    color_space,
    display_size: _,
    width,
    height,
    channels,
    data,
    image_type,
  } = &args[0]
  else {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "ImageEffect::imgvinv: Expecting an image, graphics or video instead of ",
      &args[0],
      ".",
    ));
    return Ok(unevaluated("ImageEffect", args));
  };

  // The effect spec is either a bare name or `{name, params…}`.
  let (effect, params): (String, &[Expr]) = match &args[1] {
    Expr::String(name) => (name.clone(), &[]),
    Expr::List(items) if !items.is_empty() => match &items[0] {
      Expr::String(name) => (name.clone(), &items[1..]),
      _ => return Ok(unevaluated("ImageEffect", args)),
    },
    _ => return Ok(unevaluated("ImageEffect", args)),
  };
  let numeric_param = |idx: usize, default: f64| -> Option<f64> {
    match params.get(idx) {
      Some(expr) => crate::functions::math_ast::try_eval_to_f64(expr),
      None => Some(default),
    }
  };

  // Noise touches the color channels only; a trailing alpha channel (2 for
  // grayscale + alpha, 4 for RGBA) keeps its original values.
  let ch = *channels as usize;
  let color_channels = match ch {
    2 => 1,
    4 => 3,
    n => n,
  };

  if effect == "Comics" {
    return Ok(comics_effect(args, params, *width, *height, ch, data));
  }

  let new_data: Vec<f64> = match effect.as_str() {
    "SaltPepperNoise" => {
      let Some(density) = numeric_param(0, 0.05) else {
        return Ok(unevaluated("ImageEffect", args));
      };
      let mut out = data.as_ref().clone();
      crate::with_rng(|rng| {
        for pixel in out.chunks_mut(ch) {
          if rng.random_range(0.0..1.0) < density {
            let value = if rng.random_range(0.0..1.0) < 0.5 {
              0.0
            } else {
              1.0
            };
            for channel in pixel.iter_mut().take(color_channels) {
              *channel = value;
            }
          }
        }
      });
      out
    }
    "GaussianNoise" => {
      let Some(sigma) = numeric_param(0, 0.1) else {
        return Ok(unevaluated("ImageEffect", args));
      };
      let mut out = data.as_ref().clone();
      crate::with_rng(|rng| {
        let normal = rand_distr::Normal::new(0.0f64, sigma.abs())
          .unwrap_or(rand_distr::Normal::new(0.0f64, 0.0).unwrap());
        for pixel in out.chunks_mut(ch) {
          for channel in pixel.iter_mut().take(color_channels) {
            *channel += rng.sample(normal);
          }
        }
      });
      out
    }
    // `{"Noise", a}`: zero-mean uniform noise of amplitude `a`, i.e. each
    // channel gets an independent draw from `[-a, a]` added to it. Not
    // clipped to [0, 1], matching `"GaussianNoise"` above.
    "Noise" => {
      let Some(amplitude) = numeric_param(0, 0.1) else {
        return Ok(unevaluated("ImageEffect", args));
      };
      let mut out = data.as_ref().clone();
      crate::with_rng(|rng| {
        for pixel in out.chunks_mut(ch) {
          for channel in pixel.iter_mut().take(color_channels) {
            *channel += rng.random_range(-amplitude.abs()..=amplitude.abs());
          }
        }
      });
      out
    }
    "PoissonNoise" => {
      let Some(amount) = numeric_param(0, 0.1) else {
        return Ok(unevaluated("ImageEffect", args));
      };
      // Shot noise needs a strictly positive scale. Zero and negative
      // scales leave ImageEffect unevaluated in Wolfram Language.
      if !amount.is_finite() || amount <= 0.0 {
        return Ok(unevaluated("ImageEffect", args));
      }
      let mut out = data.as_ref().clone();
      if amount > 0.0 {
        crate::with_rng(|rng| {
          for pixel in out.chunks_mut(ch) {
            for channel in pixel.iter_mut().take(color_channels) {
              let lambda = channel.max(0.0) / amount;
              *channel = match rand_distr::Poisson::new(lambda) {
                Ok(dist) => rng.sample(dist) * amount,
                Err(_) => 0.0,
              };
            }
          }
        });
      }
      out
    }
    "Solarization" => {
      let Some(threshold) = numeric_param(0, 0.5) else {
        return Ok(unevaluated("ImageEffect", args));
      };
      let mut out = data.as_ref().clone();
      for pixel in out.chunks_mut(ch) {
        for channel in pixel.iter_mut().take(color_channels) {
          if *channel > threshold {
            *channel = 1.0 - *channel;
          }
        }
      }
      out
    }
    "OilPainting" | "Charcoal" => {
      let default_radius = if effect == "OilPainting" { 2.0 } else { 1.0 };
      let Some(radius) = numeric_param(0, default_radius) else {
        return Ok(unevaluated("ImageEffect", args));
      };
      let radius = radius.round().max(0.0) as i64;
      let (w, h) = (*width as i64, *height as i64);
      let intensity = |x: i64, y: i64| -> f64 {
        let base = ((y.clamp(0, h - 1) * w + x.clamp(0, w - 1)) as usize) * ch;
        data[base..base + color_channels].iter().sum::<f64>()
          / color_channels as f64
      };
      let mut out = data.as_ref().clone();
      for y in 0..h {
        for x in 0..w {
          let base = ((y * w + x) as usize) * ch;
          if effect == "Charcoal" {
            let dx = intensity(x + radius, y) - intensity(x - radius, y);
            let dy = intensity(x, y + radius) - intensity(x, y - radius);
            let value = 1.0 - ((dx.abs() + dy.abs()) * 2.0).min(1.0);
            for channel in &mut out[base..base + color_channels] {
              *channel = value;
            }
          } else {
            const LEVELS: usize = 20;
            let mut count = [0usize; LEVELS];
            let mut sums = vec![vec![0.0; color_channels]; LEVELS];
            for ny in (y - radius).max(0)..=(y + radius).min(h - 1) {
              for nx in (x - radius).max(0)..=(x + radius).min(w - 1) {
                let level = ((intensity(nx, ny) * LEVELS as f64) as usize)
                  .min(LEVELS - 1);
                let nbase = ((ny * w + nx) as usize) * ch;
                count[level] += 1;
                for (sum, value) in sums[level]
                  .iter_mut()
                  .zip(&data[nbase..nbase + color_channels])
                {
                  *sum += value;
                }
              }
            }
            // Ties go to the darker level so the result is deterministic.
            let best =
              (0..LEVELS).max_by_key(|&l| (count[l], LEVELS - l)).unwrap();
            for (channel, sum) in
              out[base..base + color_channels].iter_mut().zip(&sums[best])
            {
              *channel = sum / count[best] as f64;
            }
          }
        }
      }
      out
    }
    // `{"MotionBlur", r, θ}`: the mean of 2r + 1 bilinear samples, one
    // pixel apart, on the line through the pixel at θ degrees from the
    // horizontal (counterclockwise, y pointing up); edges are clamped.
    "MotionBlur" => {
      let (Some(radius), Some(angle)) =
        (numeric_param(0, 5.0), numeric_param(1, 0.0))
      else {
        return Ok(unevaluated("ImageEffect", args));
      };
      let radius = radius.round().max(0.0) as i64;
      let (dy, dx) = angle.to_radians().sin_cos();
      let (w, h) = (*width as usize, *height as usize);
      let at = |x: usize, y: usize, c: usize| data[(y * w + x) * ch + c];
      let sample = |fx: f64, fy: f64, c: usize| -> f64 {
        let fx = fx.clamp(0.0, (w - 1) as f64);
        let fy = fy.clamp(0.0, (h - 1) as f64);
        let (x0, y0) = (fx.floor() as usize, fy.floor() as usize);
        let (x1, y1) = ((x0 + 1).min(w - 1), (y0 + 1).min(h - 1));
        let (tx, ty) = (fx - x0 as f64, fy - y0 as f64);
        let top = at(x0, y0, c) * (1.0 - tx) + at(x1, y0, c) * tx;
        let bottom = at(x0, y1, c) * (1.0 - tx) + at(x1, y1, c) * tx;
        top * (1.0 - ty) + bottom * ty
      };
      let taps = (2 * radius + 1) as f64;
      let mut out = data.as_ref().clone();
      if w > 0 && h > 0 {
        for y in 0..h {
          for x in 0..w {
            let base = (y * w + x) * ch;
            for c in 0..color_channels {
              let sum: f64 = (-radius..=radius)
                .map(|t| {
                  let t = t as f64;
                  sample(x as f64 + t * dx, y as f64 - t * dy, c)
                })
                .sum();
              out[base + c] = sum / taps;
            }
          }
        }
      }
      out
    }
    _ => return Ok(unevaluated("ImageEffect", args)),
  };

  Ok(requantize_filtered(Expr::Image {
    color_space: *color_space,
    display_size: None,
    width: *width,
    height: *height,
    channels: *channels,
    data: Arc::new(new_data),
    image_type: *image_type,
  }))
}

/// `ImageEffect[img, {"Comics", {t1, t2}}]`: a black-and-white "comic"
/// rendering. Pixels whose luminance lies above `t2` turn white, those not
/// above `t1` black, and the band in between is white with one black dot in
/// every five pixels, two columns further left on each next row. The result
/// is a single-channel `"Byte"` image. A bare `"Comics"` uses the thresholds
/// `{0.3, 0.6}`; anything but a pair of numbers leaves the call unevaluated.
/// Wolfram also draws edges in black, by a filter that is not decoded (see
/// `conformance_gaps.md`).
fn comics_effect(
  args: &[Expr],
  params: &[Expr],
  width: u32,
  height: u32,
  ch: usize,
  data: &[f64],
) -> Expr {
  let num = crate::functions::math_ast::try_eval_to_f64;
  let thresholds = match params {
    [] => Some((0.3, 0.6)),
    [Expr::List(pair)] if pair.len() == 2 => num(&pair[0]).zip(num(&pair[1])),
    _ => None,
  };
  let Some((t1, t2)) =
    thresholds.filter(|(a, b)| a.is_finite() && b.is_finite())
  else {
    return unevaluated("ImageEffect", args);
  };

  let (w, h) = (width as usize, height as usize);
  let mut out = Vec::with_capacity(w * h);
  for y in 0..h {
    for x in 0..w {
      let base = (y * w + x) * ch;
      let lum = if ch >= 3 {
        0.299 * data[base] + 0.587 * data[base + 1] + 0.114 * data[base + 2]
      } else {
        data[base]
      };
      // Pixels are single precision.
      let lum = f64::from(lum as f32);
      let white = lum > t2 || (lum > t1 && (x + 2 * y) % 5 != 2);
      out.push(if white { 1.0 } else { 0.0 });
    }
  }
  Expr::Image {
    color_space: None,
    display_size: None,
    width,
    height,
    channels: 1,
    data: Arc::new(out),
    image_type: ImageType::Byte,
  }
}

/// Resolve the radius specification shared by `Blur`, `Sharpen` and
/// `EdgeDetect` into the pair `(rows, columns)` of per-axis radii.
/// `None` means the call was reported and should be left unevaluated:
/// `<head>::imginv` for a first argument that is not an image,
/// `<head>::bdrad` for a radius that is neither a non-negative number
/// nor a pair of them.
fn blur_radius_pair(head: &str, args: &[Expr]) -> Option<(f64, f64)> {
  if !matches!(&args[0], Expr::Image { .. }) {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      &format!("{head}::imginv: Expecting an image or graphics instead of "),
      &args[0],
      ".",
    ));
    return None;
  }

  // A radius is usable only if it is a plain non-negative number.
  let non_negative = |expr: &Expr| {
    crate::functions::math_ast::try_eval_to_f64(expr)
      .filter(|value| *value >= 0.0)
  };
  let bdrad = |spec: &Expr| {
    crate::emit_message(&crate::syntax::format_message_pieces(&[
crate::syntax::MessagePiece::Text(format!("{head}::bdrad: The specified radius ")),
crate::syntax::MessagePiece::Expr(spec),
crate::syntax::MessagePiece::Text(" should be either a non-negative number or a list of 2 non-negative numbers.".to_string()),
]));
  };

  match args.get(1) {
    None => Some((2.0, 2.0)),
    // `{r_rows, r_columns}` — the first radius applies across rows, i.e.
    // vertically, matching wolframscript's row-then-column convention.
    Some(Expr::List(items)) if items.len() == 2 => {
      if let (Some(rows), Some(columns)) =
        (non_negative(&items[0]), non_negative(&items[1]))
      {
        Some((rows, columns))
      } else {
        bdrad(&args[1]);
        None
      }
    }
    Some(spec) => {
      if let Some(radius) = non_negative(spec) {
        Some((radius, radius))
      } else {
        bdrad(spec);
        None
      }
    }
  }
}

/// The kernels `Blur` and `Sharpen` filter with. Neither reaches further
/// than half way across the image: along an axis of `n` pixels the radius
/// is capped at `Ceiling[n/2]`, standard deviation included, so
/// `Blur[image, 5]` on a two-pixel-wide image is `Blur[image, 1]`.
/// `GaussianFilter`, `GradientFilter` and `EdgeDetect` apply no such cap.
fn blur_radius_axes(
  head: &str,
  args: &[Expr],
) -> Option<(GaussianAxis, GaussianAxis)> {
  let (rows, columns) = blur_radius_pair(head, args)?;
  let Expr::Image { width, height, .. } = &args[0] else {
    return None;
  };
  let cap = |extent: u32| ((extent as f64) / 2.0).ceil().max(1.0);
  Some((
    gaussian_axis_from_radius(rows.min(cap(*height))),
    gaussian_axis_from_radius(columns.min(cap(*width))),
  ))
}

/// Thumbnail[image] / Thumbnail[image, n] — return a smaller version
/// of the image whose longer side is capped at `n` pixels (default
/// 150). The aspect ratio is preserved. Equivalent to
/// `ImageResize[image, {n}]` for the down-scaling case.
pub fn thumbnail_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.is_empty() || args.len() > 2 {
    return Err(InterpreterError::EvaluationError(
      "Thumbnail expects 1 or 2 arguments".into(),
    ));
  }
  if !matches!(&args[0], Expr::Image { .. }) {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "Thumbnail::imginv: Expecting an image or a file name instead of ",
      &args[0],
      ".",
    ));
    return Ok(unevaluated("Thumbnail", args));
  }
  let size_arg = if args.len() == 2 {
    expr_to_f64(&args[1])? as i64
  } else {
    150
  };
  image_resize_ast(&[
    args[0].clone(),
    Expr::List(vec![Expr::Integer(size_arg as i128)].into()),
  ])
}
/// ImageAdjust[img] or ImageAdjust[img, contrast]
/// Auto-rescale to [0,1]; optional contrast adjustment
/// A scalar volume `Image3D[{{{v, …}, …}, …}, opts]`: its dimensions
/// (depth, rows, columns as nested), the values in row-major order and the
/// trailing options. Leaves may be any exact or inexact numeric constant.
/// `None` for anything else (stacks of images, color volumes, …).
fn image3d_scalar_volume(
  e: &Expr,
) -> Option<([usize; 3], Vec<f64>, Vec<Expr>)> {
  let Expr::FunctionCall { name, args } = e else {
    return None;
  };
  if name != "Image3D" || args.is_empty() {
    return None;
  }
  let Expr::List(planes) = &args[0] else {
    return None;
  };
  // A stack of equally sized single-channel images.
  if let Some(Expr::Image { width, height, .. }) = planes.first() {
    let (w, h) = (*width as usize, *height as usize);
    let mut vals = Vec::with_capacity(planes.len() * w * h);
    for plane in planes {
      let Expr::Image {
        width,
        height,
        channels: 1,
        data,
        ..
      } = plane
      else {
        return None;
      };
      if (*width as usize, *height as usize) != (w, h) {
        return None;
      }
      vals.extend(data.iter().copied());
    }
    return Some(([planes.len(), h, w], vals, args[1..].to_vec()));
  }
  let mut vals = Vec::new();
  let mut dims = [planes.len(), 0, 0];
  for (i, plane) in planes.iter().enumerate() {
    let Expr::List(rows) = plane else {
      return None;
    };
    if i == 0 {
      dims[1] = rows.len();
    } else if rows.len() != dims[1] {
      return None;
    }
    for (j, row) in rows.iter().enumerate() {
      let Expr::List(cells) = row else {
        return None;
      };
      if i == 0 && j == 0 {
        dims[2] = cells.len();
      } else if cells.len() != dims[2] {
        return None;
      }
      for c in cells {
        vals.push(crate::functions::math_ast::try_eval_to_f64(c)?);
      }
    }
  }
  if vals.is_empty() {
    return None;
  }
  Some((dims, vals, args[1..].to_vec()))
}

/// Rebuild `Image3D[volume, opts]` from row-major values.
fn image3d_from_volume(
  dims: [usize; 3],
  vals: &[f64],
  opts: Vec<Expr>,
) -> Expr {
  let [d0, d1, d2] = dims;
  let volume = Expr::List(
    (0..d0)
      .map(|i| {
        Expr::List(
          (0..d1)
            .map(|j| {
              Expr::List(
                (0..d2)
                  .map(|k| Expr::Real(vals[(i * d1 + j) * d2 + k]))
                  .collect(),
              )
            })
            .collect(),
        )
      })
      .collect(),
  );
  let mut args = vec![volume];
  args.extend(opts);
  call("Image3D", args)
}

/// A volume `Image3D[data, rest…]` with any number of channels: a scalar
/// volume (rank-3 data, one channel) or an interleaved color volume
/// (rank-4 data `{{{{c1, c2, …}, …}, …}, …}`). Gives the dimensions
/// `[depth, rows, columns]`, the channel count, the values in row-major
/// order (channels innermost) and the remaining arguments.
fn image3d_channel_volume(
  e: &Expr,
) -> Option<([usize; 3], usize, Vec<f64>, Vec<Expr>)> {
  if let Some((dims, vals, opts)) = image3d_scalar_volume(e) {
    return Some((dims, 1, vals, opts));
  }
  let Expr::FunctionCall { name, args } = e else {
    return None;
  };
  if name != "Image3D" || args.is_empty() {
    return None;
  }
  let Expr::List(planes) = &args[0] else {
    return None;
  };
  let mut dims = [planes.len(), 0, 0];
  let mut channels = 0;
  let mut vals = Vec::new();
  for (i, plane) in planes.iter().enumerate() {
    let Expr::List(rows) = plane else {
      return None;
    };
    if i == 0 {
      dims[1] = rows.len();
    } else if rows.len() != dims[1] {
      return None;
    }
    for (j, row) in rows.iter().enumerate() {
      let Expr::List(voxels) = row else {
        return None;
      };
      if i == 0 && j == 0 {
        dims[2] = voxels.len();
      } else if voxels.len() != dims[2] {
        return None;
      }
      for voxel in voxels {
        let Expr::List(cs) = voxel else {
          return None;
        };
        if channels == 0 {
          channels = cs.len();
        }
        if cs.len() != channels || channels == 0 {
          return None;
        }
        for c in cs {
          vals.push(crate::functions::math_ast::try_eval_to_f64(c)?);
        }
      }
    }
  }
  if vals.is_empty() {
    return None;
  }
  Some((dims, channels, vals, args[1..].to_vec()))
}

/// Rebuild `Image3D[data, opts]` from row-major values with `channels`
/// values per voxel.
fn image3d_from_channels(
  dims: [usize; 3],
  channels: usize,
  vals: &[f64],
  opts: Vec<Expr>,
) -> Expr {
  if channels == 1 {
    return image3d_from_volume(dims, vals, opts);
  }
  let [d0, d1, d2] = dims;
  let at = |i: usize, j: usize, k: usize| {
    let base = ((i * d1 + j) * d2 + k) * channels;
    Expr::List(
      (0..channels)
        .map(|c| Expr::Real(vals[base + c]))
        .collect::<Vec<_>>()
        .into(),
    )
  };
  let volume = Expr::List(
    (0..d0)
      .map(|i| {
        Expr::List(
          (0..d1)
            .map(|j| Expr::List((0..d2).map(|k| at(i, j, k)).collect()))
            .collect(),
        )
      })
      .collect(),
  );
  let mut args = vec![volume];
  args.extend(opts);
  call("Image3D", args)
}

/// Filter a volume (`channels` values per voxel, row-major) with a
/// separable kernel per axis (`kernels[0]` along the depth, then rows, then
/// columns), padding by repeating the edge voxel.
fn convolve_volume_separable(
  dims: [usize; 3],
  channels: usize,
  vals: &[f64],
  kernels: [&[f64]; 3],
) -> Vec<f64> {
  let [_, d1, d2] = dims;
  let strides = [d1 * d2 * channels, d2 * channels, channels];
  let mut cur = vals.to_vec();
  for (axis, &len) in dims.iter().enumerate() {
    let stride = strides[axis];
    let mut next = cur.clone();
    for start in 0..cur.len() {
      // Visit each line once, from its first element along `axis`.
      if !(start / stride).is_multiple_of(len) {
        continue;
      }
      let line: Vec<f64> = (0..len).map(|t| cur[start + t * stride]).collect();
      let out =
        crate::functions::math_ast::convolve_edge_padded(&line, kernels[axis]);
      for (t, v) in out.into_iter().enumerate() {
        next[start + t * stride] = v;
      }
    }
    cur = next;
  }
  cur
}

/// The positional pixel type of `Image3D[data, "Byte", …]`, if any.
fn image3d_positional_type(rest: &[Expr]) -> Option<ImageType> {
  match rest.first() {
    Some(Expr::String(s)) => match s.as_str() {
      "Bit" => Some(ImageType::Bit),
      "Byte" => Some(ImageType::Byte),
      "Bit16" => Some(ImageType::Bit16),
      "Real32" => Some(ImageType::Real32),
      "Real64" | "Real" => Some(ImageType::Real64),
      _ => None,
    },
    _ => None,
  }
}

/// `Sharpen[vol, r]` of an `Image3D` volume: `3 vol - 2 GaussianFilter[vol,
/// r]` (the radius capped at half of each axis, as for images), rounded
/// back onto the grid of an integer pixel type.
fn sharpen_volume(args: &[Expr]) -> Option<Expr> {
  let (dims, channels, vals, rest) = image3d_channel_volume(&args[0])?;
  let radius = match args.get(1) {
    None => 2.0,
    Some(r) => {
      crate::functions::math_ast::try_eval_to_f64(r).filter(|r| *r >= 0.0)?
    }
  };
  let kernels: Vec<Vec<f64>> = dims
    .iter()
    .map(|&n| {
      let cap = (n as f64 / 2.0).ceil().max(1.0);
      let axis = gaussian_axis_from_radius(radius.min(cap));
      gaussian_filter_kernel(axis.radius, axis.sigma)
    })
    .collect();
  let blurred = convolve_volume_separable(
    dims,
    channels,
    &vals,
    [&kernels[0], &kernels[1], &kernels[2]],
  );
  let levels = match image3d_positional_type(&rest) {
    Some(ImageType::Byte) => Some(255.0),
    Some(ImageType::Bit16) => Some(65535.0),
    _ => None,
  };
  // An integer-typed volume holds its raw levels (0‥255 for "Byte").
  let sharpened: Vec<f64> = vals
    .iter()
    .zip(&blurred)
    .map(|(v, b)| {
      let s = 3.0 * v - 2.0 * b;
      match levels {
        Some(l) => s.round().clamp(0.0, l),
        None => s,
      }
    })
    .collect();
  let volume = image3d_from_channels(dims, channels, &sharpened, rest);
  Some(if levels.is_some() {
    integer_voxels(volume)
  } else {
    volume
  })
}

/// `Image3D[data, …]` with the (whole-valued) voxels of `data` as integers,
/// the way an integer-typed volume stores its levels.
fn integer_voxels(volume: Expr) -> Expr {
  fn to_int(e: &Expr) -> Expr {
    match e {
      Expr::List(items) => Expr::List(items.iter().map(to_int).collect()),
      Expr::Real(r) => Expr::Integer(*r as i128),
      other => other.clone(),
    }
  }
  match &volume {
    Expr::FunctionCall { name, args } if !args.is_empty() => {
      let mut args = args.to_vec();
      args[0] = to_int(&args[0]);
      Expr::FunctionCall {
        name: name.clone(),
        args: args.into(),
      }
    }
    _ => volume,
  }
}

pub fn image_adjust_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.is_empty() || args.len() > 4 {
    return Err(InterpreterError::EvaluationError(
      "ImageAdjust expects 1 to 4 arguments".into(),
    ));
  }
  // A scalar volume is stretched to the full [0, 1] range, like a 2D image.
  if args.len() == 1
    && let Some((dims, vals, opts)) = image3d_scalar_volume(&args[0])
  {
    let lo = vals.iter().copied().fold(f64::INFINITY, f64::min);
    let hi = vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let scaled: Vec<f64> = if hi > lo {
      vals.iter().map(|v| (v - lo) / (hi - lo)).collect()
    } else {
      vals
    };
    return Ok(image3d_from_volume(dims, &scaled, opts));
  }
  let coerced;
  let args: &[Expr] = if !matches!(&args[0], Expr::Image { .. })
    && let Some(img) = coerce_graphics_to_image(&args[0])
  {
    let mut v = args.to_vec();
    v[0] = img;
    coerced = v;
    &coerced
  } else {
    args
  };

  let Expr::Image {
    color_space: _,
    display_size: _,
    width,
    height,
    channels,
    data,
    image_type,
  } = &args[0]
  else {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "ImageAdjust::imginv: Expecting an image or graphics instead of ",
      &args[0],
      ".",
    ));
    return Ok(unevaluated("ImageAdjust", args));
  };

  // 1-arg form: rescale to [0, 1] using actual min/max.
  // 2-arg scalar form: contrast curve, no rescaling.
  // 2-arg {c, b} / {c, b, γ} form: gamma correction first, then
  // brightness, then contrast — the order wolframscript applies them in
  // (`ImageAdjust[Image[{{0.5}}], {0.5, 0.2, 2}]` is 0.2: 0.5^2 = 0.25,
  // times 1.2 is 0.3, then 0.5 + 1.5*(0.3 - 0.5)).
  enum Adjust {
    Rescale,
    /// contrast, brightness, gamma
    Curve(f64, f64, f64),
  }
  let mode = if args.len() == 1 {
    Adjust::Rescale
  } else if let Expr::List(items) = &args[1]
    && (items.len() == 2 || items.len() == 3)
  {
    let gamma = match items.get(2) {
      Some(g) => expr_to_f64(g)?,
      None => 1.0,
    };
    Adjust::Curve(expr_to_f64(&items[0])?, expr_to_f64(&items[1])?, gamma)
  } else if let Expr::List(_) = &args[1] {
    // A list of any other length isn't a spec ImageAdjust knows.
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "ImageAdjust::arg2: Invalid correction parameters ",
      &args[1],
      ".",
    ));
    return Ok(unevaluated("ImageAdjust", args));
  } else {
    Adjust::Curve(expr_to_f64(&args[1])?, 0.0, 1.0)
  };

  // Real32 images store f32-quantized values in an f64 buffer. Round
  // each pixel to its f32 representation before the computation and
  // again on the way out so the result matches wolframscript's f32
  // image arithmetic.
  let is_real32 = matches!(image_type, ImageType::Real32);
  let snap = |v: f64| -> f64 { if is_real32 { (v as f32) as f64 } else { v } };
  // `{imin, imax}` (third argument) maps that input range onto [0, 1]
  // before the correction; `{omin, omax}` (fourth) maps the result onto
  // that output range.
  let range_arg = |i: usize| -> Result<Option<(f64, f64)>, InterpreterError> {
    match args.get(i) {
      Some(Expr::List(r)) if r.len() == 2 => {
        Ok(Some((expr_to_f64(&r[0])?, expr_to_f64(&r[1])?)))
      }
      _ => Ok(None),
    }
  };
  let input_range = range_arg(2)?;
  let output_range = range_arg(3)?;
  let apply = |v: f64| -> f64 {
    let v = snap(v);
    let v = match input_range {
      Some((lo, hi)) if hi != lo => ((v - lo) / (hi - lo)).clamp(0.0, 1.0),
      _ => v,
    };
    let r = match mode {
      Adjust::Rescale => unreachable!(),
      Adjust::Curve(c, b, gamma) => {
        let after_g = if gamma == 1.0 {
          v
        } else {
          v.max(0.0).powf(gamma)
        };
        let after_b = (after_g * (1.0 + b)).clamp(0.0, 1.0);
        (0.5 + (1.0 + c) * (after_b - 0.5)).clamp(0.0, 1.0)
      }
    };
    let r = match output_range {
      Some((lo, hi)) => lo + r * (hi - lo),
      None => r,
    };
    snap(r)
  };

  let new_data: Vec<f64> = if matches!(mode, Adjust::Rescale) {
    // Each channel is stretched over [0, 1] on its own; a constant
    // channel becomes 0.
    let ch = (*channels as usize).max(1);
    let mut bounds = vec![(f64::INFINITY, f64::NEG_INFINITY); ch];
    for (i, &v) in data.iter().enumerate() {
      let (lo, hi) = &mut bounds[i % ch];
      *lo = lo.min(v);
      *hi = hi.max(v);
    }
    data
      .iter()
      .enumerate()
      .map(|(i, &v)| {
        let (lo, hi) = bounds[i % ch];
        if hi > lo {
          snap((snap(v) - snap(lo)) as f32 as f64 / (snap(hi) - snap(lo)))
        } else {
          0.0
        }
      })
      .collect()
  } else {
    data.iter().map(|&v| apply(v)).collect()
  };

  // An integer image stores quantized levels, and wolframscript rounds the
  // adjusted values back onto that grid — an adjusted `"Byte"` pixel is
  // always some n/255, an adjusted `"Bit16"` one some n/65535.
  let levels = match image_type {
    ImageType::Bit => Some(1.0),
    ImageType::Byte => Some(255.0),
    ImageType::Bit16 => Some(65535.0),
    ImageType::Real32 | ImageType::Real64 => None,
  };
  let new_data: Vec<f64> = match levels {
    Some(max) => new_data.iter().map(|v| (v * max).round() / max).collect(),
    None => new_data,
  };

  Ok(Expr::Image {
    color_space: None,
    display_size: None,
    width: *width,
    height: *height,
    channels: *channels,
    data: Arc::new(new_data),
    image_type: *image_type,
  })
}

/// HistogramTransform[img] — histogram equalization: pixel values are
/// replaced by their empirical cumulative distribution, so the resulting
/// histogram is as flat as the (discrete) data allows. Wolfram documents
/// this as `HistogramTransform[img, UniformDistribution[{0, 1}]]` and, for
/// a multichannel image, as operating separately on each channel; both are
/// what happens here.
///
/// The map is the textbook one,
/// `(cdf[v] - cdf[min]) / (1 - cdf[min])`, which pins the darkest value to
/// 0 and the brightest to 1. An already-uniform ramp is therefore left
/// alone, and a constant channel — an opaque alpha channel, say, where the
/// denominator vanishes — passes through untouched.
///
/// Only the one-argument form is implemented; a second argument (a
/// distribution or reference image) is left unevaluated.
pub fn histogram_transform_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let Expr::Image {
    color_space,
    display_size: _,
    width,
    height,
    channels,
    data,
    image_type,
  } = &args[0]
  else {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "HistogramTransform::imginv: ",
      &args[0],
      " should be an image, a dataset or a list of datasets.",
    ));
    return Ok(unevaluated("HistogramTransform", args));
  };
  if args.len() != 1 {
    return Ok(unevaluated("HistogramTransform", args));
  }

  let ch = *channels as usize;
  let pixels = (*width as usize) * (*height as usize);
  if pixels == 0 || ch == 0 {
    return Ok(args[0].clone());
  }
  let mut new_data = data.as_ref().clone();
  for c_idx in 0..ch {
    let mut sorted: Vec<f64> =
      (0..pixels).map(|i| data[i * ch + c_idx]).collect();
    sorted
      .sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = sorted.len() as f64;
    for i in 0..pixels {
      let v = data[i * ch + c_idx];
      // The *midpoint* of the value's own step of the cumulative
      // distribution — the share of pixels strictly below it plus half the
      // share sitting on it. Every pixel of one value therefore lands in the
      // middle of the band the equalization gives that value, so a channel
      // whose values are the 256 display levels comes back unchanged and a
      // constant channel comes back at 0.5.
      let below = sorted.partition_point(|&s| s < v) as f64;
      let equal = sorted.partition_point(|&s| s <= v) as f64 - below;
      let mid = (below + equal / 2.0) / n;
      // The distribution runs over 256 display levels but the levels
      // themselves are `k/255`, so the band midpoints are rescaled from the
      // one range to the other.
      new_data[i * ch + c_idx] = ((mid * 256.0 - 0.5) / 255.0).clamp(0.0, 1.0);
    }
  }
  Ok(Expr::Image {
    color_space: *color_space,
    display_size: None,
    width: *width,
    height: *height,
    channels: *channels,
    data: Arc::new(new_data),
    image_type: *image_type,
  })
}

/// The colors `ImageHistogram` draws each channel's curve in: gray for a
/// single-channel image, otherwise red/green/blue for the first three
/// channels and gray for any beyond that (e.g. an alpha channel).
fn image_histogram_channel_colors(
  channels: usize,
) -> Vec<crate::functions::graphics::Color> {
  use crate::functions::graphics::Color;
  if channels <= 1 {
    return vec![Color::new(0.5, 0.5, 0.5)];
  }
  [
    Color::new(1.0, 0.0, 0.0),
    Color::new(0.0, 0.65, 0.0),
    Color::new(0.0, 0.0, 1.0),
  ]
  .into_iter()
  .chain(std::iter::repeat(Color::new(0.5, 0.5, 0.5)))
  .take(channels)
  .collect()
}

fn image_histogram_chart_options() -> crate::functions::chart::ChartOptions {
  crate::functions::chart::ChartOptions {
    svg_width: crate::functions::plot::DEFAULT_WIDTH,
    svg_height: crate::functions::plot::DEFAULT_HEIGHT,
    full_width: false,
    chart_labels: Vec::new(),
    chart_labels_group_level: false,
    chart_label_position: crate::functions::chart::LabelPosition::Below,
    plot_label: None,
    axes_label: None,
    frame_label: None,
    chart_style: Vec::new(),
    chart_style_scheme: None,
    chart_style_indexed: None,
    chart_legends: Vec::new(),
    chart_legends_auto: false,
    legend_layout: crate::functions::plot::LegendLayout::Column,
    plot_range_x: Some((0.0, 255.0)),
    plot_range_y: None,
    grid_x_lines: Vec::new(),
    grid_lines_in_front: false,
    plot_range_scalar: false,
    axes_origin: (None, None),
    bar_origin_left: false,
    labeling_function: None,
    ticks_x: None,
    ticks_y: None,
    ticks: true,
    axes: (true, true),
    frame_ticks: true,
    frame_edges: None,
    frame: false,
    layout: crate::functions::plot::BarLayout::Grouped,
    grid_layout: false,
    bar_origin_top: false,
    log_x: false,
    log_y: false,
    bar_edge: None,
    bar_element: crate::functions::plot::BarElement::Rectangle,
    epilog: Vec::new(),
    color_function: None,
    color_function_scaling: true,
    aspect_ratio: None,
    aspect_full: false,
    plot_range_clipping: false,
    fixed_height: false,
    image_size_given: false,
  }
}

/// ImageHistogram[image] / ImageHistogram[image, opts...] — the
/// distribution of each channel's pixel values, scaled to the usual 0-255
/// display range. `Appearance -> "Separated"` draws one histogram per
/// channel side by side; any other setting (the default, `"RGB"`,
/// `"Transparent"`, `"Stacked"`) overlays them translucently in one plot,
/// the same treatment `Histogram` already gives several datasets.
pub fn image_histogram_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.is_empty() {
    return Ok(unevaluated("ImageHistogram", args));
  }
  let Expr::Image {
    width,
    height,
    channels,
    data,
    ..
  } = &args[0]
  else {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "ImageHistogram::imginv: Expecting an image or graphics instead of ",
      &args[0],
      ".",
    ));
    return Ok(unevaluated("ImageHistogram", args));
  };

  let separated = args[1..].iter().any(|opt| {
    crate::functions::graphics::option_name_value(opt).is_some_and(
      |(name, value)| {
        name == "Appearance"
          && matches!(value.as_ref(), Expr::String(s) if s == "Separated")
      },
    )
  });

  let w = *width as usize;
  let h = *height as usize;
  let ch = (*channels as usize).max(1);
  let pixels = w * h;
  let colors = image_histogram_channel_colors(ch);
  let datasets: Vec<Vec<f64>> = (0..ch)
    .map(|c| (0..pixels).map(|i| data[i * ch + c] * 255.0).collect())
    .collect();
  let bin_spec = crate::functions::plot::BinSpec::Width(1.0);

  if separated {
    let mut items = Vec::with_capacity(ch);
    for (c, dataset) in datasets.iter().enumerate() {
      let mut opts = image_histogram_chart_options();
      opts.chart_style = vec![colors[c]];
      let svg = crate::functions::plot::generate_histogram_svg(
        std::slice::from_ref(dataset),
        Some(&bin_spec),
        crate::functions::plot::HistogramHeight::Count,
        &mut opts,
      )?;
      items.push(Expr::Graphics {
        svg,
        is_3d: false,
        source: None,
        head: None,
        structure: None,
      });
    }
    return crate::functions::graphics::graphics_row_ast(&[Expr::List(
      items.into(),
    )]);
  }

  let mut opts = image_histogram_chart_options();
  opts.chart_style = colors;
  let svg = crate::functions::plot::generate_histogram_svg(
    &datasets,
    Some(&bin_spec),
    crate::functions::plot::HistogramHeight::Count,
    &mut opts,
  )?;
  Ok(crate::graphics_result(svg))
}

/// ImageLevels[image] / ImageLevels[image, spec] — `{value, count}` pairs for
/// the pixel values of each channel. A single-channel image gives one flat
/// list of pairs, a multichannel image one such list per channel. With `n`
/// the range splits into n bins `[k/n, (k+1)/n)` labeled by their lower
/// edge (the top value counting in the last); without a spec a bit image
/// counts its two values `0` and `1` and every other image uses 256 bins;
/// `"Byte"` counts the 256 byte values and `All` every distinct value.
pub fn image_levels_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.is_empty() || args.len() > 2 {
    return Ok(unevaluated("ImageLevels", args));
  }
  let Expr::Image {
    width,
    height,
    channels,
    data,
    image_type,
    ..
  } = &args[0]
  else {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "ImageLevels::imginv: Expecting an image or graphics instead of ",
      &args[0],
      ".",
    ));
    return Ok(unevaluated("ImageLevels", args));
  };

  enum Spec {
    Bins(usize),
    Bits,
    Bytes,
    Distinct,
  }
  let spec = match args.get(1) {
    None if matches!(image_type, ImageType::Bit) => Spec::Bits,
    None => Spec::Bins(256),
    Some(Expr::Integer(n)) if *n >= 1 => Spec::Bins(*n as usize),
    Some(Expr::String(s)) if s == "Byte" => Spec::Bytes,
    Some(Expr::Identifier(s)) if s == "All" => Spec::Distinct,
    Some(other) => {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "ImageLevels::arg2: ",
        other,
        " is not a positive integer, \"Byte\" or All.",
      ));
      return Ok(unevaluated("ImageLevels", args));
    }
  };

  let pixels = (*width as usize) * (*height as usize);
  let ch = (*channels as usize).max(1);
  let pair = |value: Expr, count: i128| {
    Expr::List(vec![value, Expr::Integer(count)].into())
  };

  let per_channel: Vec<Expr> = (0..ch)
    .map(|c| {
      let values = (0..pixels).map(|i| data[i * ch + c].clamp(0.0, 1.0));
      match spec {
        Spec::Distinct => {
          let mut sorted: Vec<f64> = values.collect();
          sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
          let mut out: Vec<(f64, i128)> = Vec::new();
          for v in sorted {
            match out.last_mut() {
              Some((last, n)) if *last == v => *n += 1,
              _ => out.push((v, 1)),
            }
          }
          Expr::List(
            out
              .into_iter()
              .map(|(v, n)| pair(Expr::Real(v), n))
              .collect(),
          )
        }
        Spec::Bits | Spec::Bytes => {
          let top = if matches!(spec, Spec::Bits) {
            1.0
          } else {
            255.0
          };
          let mut counts = vec![0i128; top as usize + 1];
          for v in values {
            counts[(v * top).round() as usize] += 1;
          }
          Expr::List(
            counts
              .iter()
              .enumerate()
              .map(|(k, n)| pair(Expr::Integer(k as i128), *n))
              .collect(),
          )
        }
        Spec::Bins(n) => {
          let mut counts = vec![0i128; n];
          for v in values {
            counts[((v * n as f64).floor() as usize).min(n - 1)] += 1;
          }
          Expr::List(
            counts
              .iter()
              .enumerate()
              .map(|(k, count)| pair(Expr::Real(k as f64 / n as f64), *count))
              .collect(),
          )
        }
      }
    })
    .collect();

  if ch == 1 {
    Ok(per_channel.into_iter().next().unwrap())
  } else {
    Ok(Expr::List(per_channel.into()))
  }
}

/// ImageReflect[img] / ImageReflect[img, side] / ImageReflect[img, s1 -> s2].
/// Default: vertical (top↔bottom) flip. Horizontal / vertical sides reflect
/// across the perpendicular axis; rules between perpendicular sides do the
/// same axis flip; rules between adjacent sides reflect across a diagonal
/// (swapping width and height). Operates directly on the pixel array, so
/// pixel precision is preserved.
pub fn image_reflect_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.is_empty() || args.len() > 2 {
    return Err(InterpreterError::EvaluationError(
      "ImageReflect expects 1 or 2 arguments".into(),
    ));
  }

  // The five reflection modes Wolfram supports for 2D images.
  enum Mode {
    Vertical,     // top↔bottom (default)
    Horizontal,   // left↔right
    Diagonal,     // main diagonal, transpose
    AntiDiagonal, // anti-diagonal, transpose-then-rotate-180
  }

  let side_axis = |s: &str| -> Option<u8> {
    match s {
      "Top" | "Bottom" => Some(0),
      "Left" | "Right" => Some(1),
      _ => None,
    }
  };

  let mode = if args.len() == 1 {
    Mode::Vertical
  } else {
    match &args[1] {
      Expr::Identifier(s) => match side_axis(s) {
        Some(0) => Mode::Vertical,
        Some(1) => Mode::Horizontal,
        _ => return Ok(args[0].clone()),
      },
      Expr::Rule {
        pattern,
        replacement,
      }
      | Expr::RuleDelayed {
        pattern,
        replacement,
      } => match (pattern.as_ref(), replacement.as_ref()) {
        (Expr::Identifier(p), Expr::Identifier(r)) => {
          let (ap, ar) = (side_axis(p), side_axis(r));
          match (ap, ar) {
            (Some(0), Some(0)) => Mode::Vertical,
            (Some(1), Some(1)) => Mode::Horizontal,
            (Some(a), Some(b)) if a != b => {
              if (p == "Top" && r == "Left")
                || (p == "Left" && r == "Top")
                || (p == "Bottom" && r == "Right")
                || (p == "Right" && r == "Bottom")
              {
                Mode::Diagonal
              } else {
                Mode::AntiDiagonal
              }
            }
            _ => return Ok(args[0].clone()),
          }
        }
        _ => return Ok(args[0].clone()),
      },
      _ => return Ok(args[0].clone()),
    }
  };

  if let Expr::Image {
    color_space: _,
    display_size: _,
    width,
    height,
    channels,
    data,
    image_type,
  } = &args[0]
  {
    let w = *width as usize;
    let h = *height as usize;
    let ch = *channels as usize;
    let pixel = |r: usize, c: usize| -> &[f64] {
      let base = (r * w + c) * ch;
      &data[base..base + ch]
    };
    let mut new_data = Vec::with_capacity(data.len());
    let (new_w, new_h) = match mode {
      Mode::Vertical => {
        for r in 0..h {
          for c in 0..w {
            new_data.extend_from_slice(pixel(h - 1 - r, c));
          }
        }
        (*width, *height)
      }
      Mode::Horizontal => {
        for r in 0..h {
          for c in 0..w {
            new_data.extend_from_slice(pixel(r, w - 1 - c));
          }
        }
        (*width, *height)
      }
      Mode::Diagonal => {
        for r in 0..w {
          for c in 0..h {
            new_data.extend_from_slice(pixel(c, r));
          }
        }
        (*height, *width)
      }
      Mode::AntiDiagonal => {
        for r in 0..w {
          for c in 0..h {
            new_data.extend_from_slice(pixel(h - 1 - c, w - 1 - r));
          }
        }
        (*height, *width)
      }
    };
    Ok(Expr::Image {
      color_space: None,
      display_size: None,
      width: new_w,
      height: new_h,
      channels: *channels,
      data: Arc::new(new_data),
      image_type: *image_type,
    })
  } else {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "ImageReflect::imgvinv: Expecting an image, graphics or video instead of ",
      &args[0],
      ".",
    ));
    Ok(unevaluated("ImageReflect", args))
  }
}

/// ImageRotate[img] / ImageRotate[img, angle] — counter-clockwise rotation
/// in radians, snapped to the nearest 90° increment. Default angle is
/// Pi/2. Operates directly on the f64 pixel buffer so Real32 precision is
/// preserved (no Byte round-trip).
pub fn image_rotate_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.is_empty() {
    return Err(InterpreterError::EvaluationError(
      "ImageRotate expects 1 or 2 arguments".into(),
    ));
  }
  if !matches!(&args[0], Expr::Image { .. }) {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "ImageRotate::imginv: Expecting an image or graphics instead of ",
      &args[0],
      ".",
    ));
    return Ok(unevaluated("ImageRotate", args));
  }

  let pi = std::f64::consts::PI;
  // The angle may be given as a number or as the edge the current top should end
  // up at. Those four names are the right-angle rotations woxi already performs,
  // so they map straight onto angles.
  let angle = if args.len() >= 2 {
    match &args[1] {
      Expr::Identifier(name) | Expr::Constant(name) if name == "Top" => 0.0,
      Expr::Identifier(name) | Expr::Constant(name) if name == "Left" => {
        pi / 2.0
      }
      Expr::Identifier(name) | Expr::Constant(name) if name == "Bottom" => pi,
      Expr::Identifier(name) | Expr::Constant(name) if name == "Right" => {
        -pi / 2.0
      }
      other => {
        if let Ok(value) = expr_to_f64(other) {
          value
        } else {
          crate::emit_message(&crate::syntax::format_message_pieces(&[
crate::syntax::MessagePiece::Text("ImageRotate::imgang: Angle ".to_string()),
crate::syntax::MessagePiece::Expr(other),
crate::syntax::MessagePiece::Text(" should be a real number; one of Top, Bottom, Left or Right; or a rule from one to another.".to_string()),
]));
          return Ok(unevaluated("ImageRotate", args));
        }
      }
    }
  } else {
    pi / 2.0
  };

  let Expr::Image {
    color_space: _,
    display_size: _,
    width,
    height,
    channels,
    data,
    image_type,
  } = &args[0]
  else {
    unreachable!()
  };
  let w = *width as usize;
  let h = *height as usize;
  let ch = *channels as usize;

  let norm = ((angle % (2.0 * pi)) + 2.0 * pi) % (2.0 * pi);
  let quadrant = if (norm - pi / 2.0).abs() < 0.01 {
    1
  } else if (norm - pi).abs() < 0.01 {
    2
  } else if (norm - 3.0 * pi / 2.0).abs() < 0.01 {
    3
  } else if norm < 0.01 || (norm - 2.0 * pi).abs() < 0.01 {
    0
  } else {
    // Any other angle: the bounding box of the turned image, each pixel
    // taking the source pixel under its center (black outside), the way
    // wolframscript resamples.
    let (sin, cos) = angle.sin_cos();
    let (wf, hf) = (w as f64, h as f64);
    let size = |v: f64| (v - 1e-9).ceil().max(1.0) as usize;
    let bw = wf * cos.abs() + hf * sin.abs();
    let bh = wf * sin.abs() + hf * cos.abs();
    let (nw, nh) = (size(bw), size(bh));
    let mut out = Vec::with_capacity(nw * nh * ch);
    for r in 0..nh {
      for c in 0..nw {
        // Output pixel center relative to the center, y pointing up, scaled
        // from the whole-pixel canvas back to the exact bounding box.
        let dx = (c as f64 + 0.5 - nw as f64 / 2.0) * bw / nw as f64;
        let dy = (nh as f64 / 2.0 - (r as f64 + 0.5)) * bh / nh as f64;
        // Turned back by the angle into the source image.
        let sx = dx * cos + dy * sin + wf / 2.0;
        let sy = -dx * sin + dy * cos + hf / 2.0;
        let (col, row) = (sx.floor(), (hf - sy).floor());
        if col >= 0.0 && row >= 0.0 && (col as usize) < w && (row as usize) < h
        {
          let base = (row as usize * w + col as usize) * ch;
          out.extend_from_slice(&data[base..base + ch]);
        } else {
          out.extend(std::iter::repeat_n(0.0, ch));
        }
      }
    }
    return Ok(Expr::Image {
      color_space: None,
      display_size: None,
      width: nw as u32,
      height: nh as u32,
      channels: *channels,
      data: Arc::new(out),
      image_type: *image_type,
    });
  };

  let pixel = |r: usize, c: usize| -> &[f64] {
    let base = (r * w + c) * ch;
    &data[base..base + ch]
  };
  let mut new_data = Vec::with_capacity(w * h * ch);
  let (new_w, new_h) = match quadrant {
    0 => {
      for r in 0..h {
        for c in 0..w {
          new_data.extend_from_slice(pixel(r, c));
        }
      }
      (*width, *height)
    }
    1 => {
      // Pi/2 CCW: new dims (H, W); new(r, c) = old(c, W - 1 - r)
      let nw = h;
      let nh = w;
      for r in 0..nh {
        for c in 0..nw {
          new_data.extend_from_slice(pixel(c, w - 1 - r));
        }
      }
      (nw as u32, nh as u32)
    }
    2 => {
      // 180°: new(r, c) = old(H - 1 - r, W - 1 - c)
      for r in 0..h {
        for c in 0..w {
          new_data.extend_from_slice(pixel(h - 1 - r, w - 1 - c));
        }
      }
      (*width, *height)
    }
    _ => {
      // 3*Pi/2 CCW (== Pi/2 CW): new dims (H, W); new(r, c) = old(H - 1 - c, r)
      let nw = h;
      let nh = w;
      for r in 0..nh {
        for c in 0..nw {
          new_data.extend_from_slice(pixel(h - 1 - c, r));
        }
      }
      (nw as u32, nh as u32)
    }
  };

  Ok(Expr::Image {
    color_space: None,
    display_size: None,
    width: new_w,
    height: new_h,
    channels: *channels,
    data: Arc::new(new_data),
    image_type: *image_type,
  })
}

/// ImageResize[img, {w, h}] or ImageResize[img, w] - Resize to target dimensions
/// The source pixels (and their weights, summing to 1) that make up each
/// of `dst` output pixels when one image axis is resampled from `src`
/// pixels. A growing (or unchanged) axis interpolates linearly between the
/// two nearest source pixel centers; a shrinking axis averages every source
/// pixel the output pixel's footprint overlaps, weighted by the overlap.
fn resample_taps(src: usize, dst: usize) -> Vec<Vec<(usize, f64)>> {
  let scale = src as f64 / dst as f64;
  let last = src.saturating_sub(1);
  (0..dst)
    .map(|d| {
      if scale <= 1.0 {
        let f = ((d as f64) + 0.5) * scale - 0.5;
        let s0 = (f.floor().max(0.0) as usize).min(last);
        let s1 = (s0 + 1).min(last);
        let t = (f - s0 as f64).clamp(0.0, 1.0);
        if s0 == s1 || t == 0.0 {
          vec![(s0, 1.0)]
        } else {
          vec![(s0, 1.0 - t), (s1, t)]
        }
      } else {
        let lo = d as f64 * scale;
        let hi = lo + scale;
        let first = lo.floor() as usize;
        let end = (hi.ceil() as usize).min(src);
        (first..end)
          .filter_map(|s| {
            let overlap = (hi.min(s as f64 + 1.0) - lo.max(s as f64)) / scale;
            (overlap > 1e-12).then_some((s, overlap))
          })
          .collect()
      }
    })
    .collect()
}

pub fn image_resize_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let coerced;
  let args: &[Expr] = if !matches!(&args[0], Expr::Image { .. })
    && let Some(img) = coerce_graphics_to_image(&args[0])
  {
    let mut v = args.to_vec();
    v[0] = img;
    coerced = v;
    &coerced
  } else {
    args
  };

  if !matches!(&args[0], Expr::Image { .. }) {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "ImageResize::imginv: Expecting an image or graphics instead of ",
      &args[0],
      ".",
    ));
    return Ok(unevaluated("ImageResize", args));
  }

  // Trailing arguments are options; `Resampling -> "Nearest"` (or
  // "Constant") picks the nearest source pixel instead of interpolating.
  let mut nearest = false;
  for opt in &args[2..] {
    let Expr::Rule {
      pattern,
      replacement,
    } = opt
    else {
      return Ok(unevaluated("ImageResize", args));
    };
    if matches!(pattern.as_ref(), Expr::Identifier(n) | Expr::String(n) if n == "Resampling")
      && matches!(replacement.as_ref(), Expr::String(m) | Expr::Identifier(m) if m == "Nearest" || m == "Constant")
    {
      nearest = true;
    }
  }

  // `Scaled[s]` / `Scaled[{sx, sy}]` is a fraction of the image's own size:
  // restate it as the pixel dimensions it stands for, then resize as usual.
  let scaled;
  let args: &[Expr] = if let Expr::FunctionCall { name, args: sargs } = &args[1]
    && name == "Scaled"
    && sargs.len() == 1
    && let Expr::Image { width, height, .. } = &args[0]
    && let Some((sx, sy)) = match &sargs[0] {
      Expr::List(f) if f.len() == 2 => {
        expr_to_f64(&f[0]).ok().zip(expr_to_f64(&f[1]).ok())
      }
      f => expr_to_f64(f).ok().map(|v| (v, v)),
    }
    && sx > 0.0
    && sy > 0.0
  {
    let px = |frac: f64, side: u32| {
      Expr::Integer((frac * side as f64).round().max(1.0) as i128)
    };
    scaled = vec![
      args[0].clone(),
      Expr::List(vec![px(sx, *width), px(sy, *height)].into()),
    ];
    &scaled
  } else {
    args
  };

  // `{{wmax}, {hmax}}` fits the image inside a wmax x hmax box, keeping its
  // aspect ratio: restate it as the pixel dimensions it stands for.
  let boxed;
  let args: &[Expr] = if let Expr::List(dims) = &args[1]
    && dims.len() == 2
    && let Expr::Image { width, height, .. } = &args[0]
    && let (Expr::List(w), Expr::List(h)) = (&dims[0], &dims[1])
    && w.len() == 1
    && h.len() == 1
    && let Ok(wmax) = expr_to_f64(&w[0])
    && let Ok(hmax) = expr_to_f64(&h[0])
    && wmax > 0.0
    && hmax > 0.0
  {
    let k = (wmax / *width as f64).min(hmax / *height as f64);
    let px =
      |side: u32| Expr::Integer((k * side as f64).round().max(1.0) as i128);
    boxed = vec![
      args[0].clone(),
      Expr::List(vec![px(*width), px(*height)].into()),
    ];
    &boxed
  } else {
    args
  };

  // Validate the size specification against the form as written, so the message
  // names what the caller passed. A size that is present but not positive is
  // reported; a bare specification that is not a number at all is left alone
  // silently, both matching wolframscript. Automatic and All stand for "derive
  // this side", so they pass.
  {
    let placeholder = |e: &Expr| matches!(e, Expr::Identifier(s) | Expr::Constant(s) if s == "Automatic" || s == "All");
    let imgrssz = || {
      crate::emit_message(&crate::syntax::format_message_pieces(&[
        crate::syntax::MessagePiece::Text(
          "ImageResize::imgrssz: The size ".to_string(),
        ),
        crate::syntax::MessagePiece::Expr(&args[1]),
        crate::syntax::MessagePiece::Text(
          " is not a valid image size specification.".to_string(),
        ),
      ]));
      Ok(unevaluated("ImageResize", args))
    };
    match &args[1] {
      Expr::List(dims) if !dims.is_empty() && dims.len() <= 2 => {
        for dim in dims {
          if placeholder(dim) {
            continue;
          }
          match expr_to_f64(dim) {
            Ok(v) if v > 0.0 => {}
            // A list is reported either way — an element that is not a number
            // is as invalid as one that is not positive.
            _ => return imgrssz(),
          }
        }
      }
      other if placeholder(other) => {}
      other => match expr_to_f64(other) {
        Ok(v) if v > 0.0 => {}
        Ok(_) => return imgrssz(),
        // A bare non-numeric size may still become one later.
        Err(_) => return Ok(unevaluated("ImageResize", args)),
      },
    }
  }

  let Expr::Image {
    color_space: _,
    display_size: _,
    width,
    height,
    channels,
    data,
    image_type,
  } = &args[0]
  else {
    unreachable!()
  };
  let src_w = *width as usize;
  let src_h = *height as usize;
  let ch = *channels as usize;

  // Parse the target size.
  let is_automatic =
    |e: &Expr| matches!(e, Expr::Identifier(s) if s == "Automatic");
  let (new_w, new_h) = match &args[1] {
    Expr::List(dims) if dims.len() == 2 => {
      let auto_w = is_automatic(&dims[0]);
      let auto_h = is_automatic(&dims[1]);
      let w_opt = if auto_w {
        None
      } else {
        Some(expr_to_f64(&dims[0])? as u32)
      };
      let h_opt = if auto_h {
        None
      } else {
        Some(expr_to_f64(&dims[1])? as u32)
      };
      match (w_opt, h_opt) {
        (Some(w), Some(h)) => (w, h),
        (Some(w), None) => {
          let h = ((w as f64) * (src_h as f64) / (src_w as f64)).round() as u32;
          (w, h.max(1))
        }
        (None, Some(h)) => {
          let w = ((h as f64) * (src_w as f64) / (src_h as f64)).round() as u32;
          (w.max(1), h)
        }
        (None, None) => (*width, *height),
      }
    }
    Expr::List(dims) if dims.len() == 1 => {
      // {n}: cap the longer side at n, preserve aspect.
      let n = expr_to_f64(&dims[0])?;
      let (w, h) = if src_w >= src_h {
        let h = (n * src_h as f64 / src_w as f64).round().max(1.0) as u32;
        (n as u32, h)
      } else {
        let w = (n * src_w as f64 / src_h as f64).round().max(1.0) as u32;
        (w, n as u32)
      };
      (w, h)
    }
    other => {
      // A fractional size rounds, and never below a single pixel:
      // ImageResize[img, 0.5] is a 1x1 image, not an error.
      let w = (expr_to_f64(other)?.round().max(1.0)) as u32;
      let h = ((w as f64) * (src_h as f64) / (src_w as f64)).round() as u32;
      (w, h.max(1))
    }
  };

  let (new_w, new_h) = (new_w.max(1), new_h.max(1));

  let mut new_data = vec![0.0_f64; (new_w as usize) * (new_h as usize) * ch];
  if nearest {
    let scale_x = src_w as f64 / new_w as f64;
    let scale_y = src_h as f64 / new_h as f64;
    for ny in 0..new_h as usize {
      let sy = ((((ny as f64) + 0.5) * scale_y).floor() as usize)
        .min(src_h.saturating_sub(1));
      for nx in 0..new_w as usize {
        let sx = ((((nx as f64) + 0.5) * scale_x).floor() as usize)
          .min(src_w.saturating_sub(1));
        for c in 0..ch {
          new_data[(ny * new_w as usize + nx) * ch + c] =
            data[(sy * src_w + sx) * ch + c];
        }
      }
    }
  } else {
    // Separable resampling: each axis that grows is interpolated
    // bilinearly, each axis that shrinks averages the source pixels its
    // output pixel covers (an antialiasing box filter), so a large
    // reduction keeps soft gray edges instead of point-sampling a
    // handful of source pixels.
    let x_taps = resample_taps(src_w, new_w as usize);
    let y_taps = resample_taps(src_h, new_h as usize);
    // Horizontal pass: src_h rows of new_w pixels.
    let mut rows = vec![0.0_f64; src_h * (new_w as usize) * ch];
    for sy in 0..src_h {
      for (nx, taps) in x_taps.iter().enumerate() {
        for c in 0..ch {
          rows[(sy * new_w as usize + nx) * ch + c] = taps
            .iter()
            .map(|&(sx, w)| data[(sy * src_w + sx) * ch + c] * w)
            .sum();
        }
      }
    }
    // Vertical pass.
    for (ny, taps) in y_taps.iter().enumerate() {
      for nx in 0..new_w as usize {
        for c in 0..ch {
          new_data[(ny * new_w as usize + nx) * ch + c] = taps
            .iter()
            .map(|&(sy, w)| rows[(sy * new_w as usize + nx) * ch + c] * w)
            .sum();
        }
      }
    }
  }

  Ok(Expr::Image {
    color_space: None,
    display_size: None,
    width: new_w,
    height: new_h,
    channels: *channels,
    data: Arc::new(new_data),
    image_type: *image_type,
  })
}

/// ImageCrop[img, {{x1,y1},{x2,y2}}] - Crop to region
/// How many pixels a cropping spec removes from the low side (left, or bottom
/// in Wolfram's bottom-left origin) when `remove` pixels have to go in total.
/// `low_share` is the fraction of the removal taken from the low side: 1 for
/// `Left`/`Bottom`, 0 for `Right`/`Top`, 1/2 for `Center`. Centering splits the
/// remainder with round-half-to-even, so cropping a 4-wide image to 3 keeps the
/// leftmost three while cropping it to 1 keeps the third pixel.
fn image_crop_low_margin(low_share: f64, remove: i64) -> i64 {
  (remove as f64 * low_share).round_ties_even() as i64
}

/// The per-axis share of the removed pixels that comes off the low side
/// (left / bottom), as `(horizontal, vertical)`. The third argument is either
/// side names (`Left`, `Right`, `Top`, `Bottom`, `Center`) or a numeric pair
/// `{x, y}` in `[-1, 1]` where `-1` is the same as `Left`/`Bottom` and `1` the
/// same as `Right`/`Top`.
fn image_crop_sides(spec: &Expr) -> Option<(f64, f64)> {
  let mut horizontal = 0.5;
  let mut vertical = 0.5;
  if let Expr::List(items) = spec
    && items.len() == 2
    && let (Some(x), Some(y)) = (
      crate::functions::math_ast::try_eval_to_f64(&items[0]),
      crate::functions::math_ast::try_eval_to_f64(&items[1]),
    )
  {
    let share = |t: f64| (1.0 - t.clamp(-1.0, 1.0)) / 2.0;
    return Some((share(x), share(y)));
  }
  let names: Vec<&Expr> = match spec {
    Expr::List(items) => items.iter().collect(),
    single => vec![single],
  };
  for name in names {
    let (Expr::Identifier(s) | Expr::String(s)) = name else {
      return None;
    };
    match s.as_str() {
      "Left" => horizontal = 1.0,
      "Right" => horizontal = 0.0,
      "Bottom" => vertical = 1.0,
      "Top" => vertical = 0.0,
      "Center" => {}
      other => {
        crate::emit_message(&format!(
          "ImageCrop::cspecsym: Cropping value {other} is not one of Center, Left, Right, Top or Bottom."
        ));
        return None;
      }
    }
  }
  Some((horizontal, vertical))
}

pub fn image_crop_ast(all_args: &[Expr]) -> Result<Expr, InterpreterError> {
  // A trailing `Padding -> value` option fills the pixels added when the
  // requested size exceeds the image.
  let mut args = all_args;
  let mut padding: Option<&Expr> = None;
  while let Some((
    Expr::Rule {
      pattern,
      replacement,
    },
    rest,
  )) = args.split_last()
  {
    if matches!(&**pattern, Expr::Identifier(n) | Expr::String(n) if n == "Padding")
    {
      padding.get_or_insert(&**replacement);
    }
    args = rest;
  }
  if args.is_empty() {
    // Nothing but rules: the first is taken for the image.
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "ImageCrop::imgvinv: Expecting an image, graphics or video instead of \
       ",
      &all_args[0],
      ".",
    ));
    return Ok(unevaluated("ImageCrop", all_args));
  }
  if args.len() > 3 {
    return Ok(unevaluated("ImageCrop", all_args));
  }

  let Expr::Image {
    color_space: _,
    display_size: _,
    width,
    height,
    channels,
    data,
    image_type,
  } = &args[0]
  else {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "ImageCrop::imgvinv: Expecting an image, graphics or video instead of \
       ",
      &args[0],
      ".",
    ));
    return Ok(unevaluated("ImageCrop", args));
  };

  // ImageCrop[image, size] / ImageCrop[image, size, spec] — crop (or, when the
  // requested size is larger, pad) to an explicit width and height.
  if args.len() >= 2 {
    let echo = || Ok(unevaluated("ImageCrop", all_args));
    // Non-integer sizes (e.g. `{300, 300}/zoom`) are rounded to whole pixels.
    let pixels = |e: &Expr| {
      as_int(e).or_else(|| {
        crate::functions::math_ast::try_eval_to_f64(e)
          .filter(|v| v.is_finite())
          .map(|v| v.round() as i64)
      })
    };
    // Each dimension is `d` pixels, `UpTo[d]` (at most d), `{dmin, dmax}`
    // (the current extent clamped into that range), `Full` (no cropping)
    // or `Automatic` (follow the other dimension's aspect ratio). A
    // single spec applies to both dimensions.
    enum Dim {
      Exact(i64),
      Auto,
    }
    let dim = |e: &Expr, current: i64| -> Option<Dim> {
      match e {
        Expr::Identifier(n) if n == "Full" => Some(Dim::Exact(current)),
        Expr::Identifier(n) if n == "Automatic" => Some(Dim::Auto),
        Expr::FunctionCall { name, args: a }
          if name == "UpTo" && a.len() == 1 =>
        {
          pixels(&a[0]).map(|d| Dim::Exact(d.min(current)))
        }
        Expr::List(range) if range.len() == 2 => {
          match (pixels(&range[0]), pixels(&range[1])) {
            (Some(lo), Some(hi)) if lo <= hi => {
              Some(Dim::Exact(current.clamp(lo, hi)))
            }
            _ => None,
          }
        }
        other => pixels(other).map(Dim::Exact),
      }
    };
    let (w0, h0) = (*width as i64, *height as i64);
    let (Some(spec_w), Some(spec_h)) = (match &args[1] {
      Expr::List(size) if size.len() == 2 => {
        (dim(&size[0], w0), dim(&size[1], h0))
      }
      other => (dim(other, w0), dim(other, h0)),
    }) else {
      return echo();
    };
    let scale = |d: i64, from: i64, to: i64| {
      if from == 0 {
        0
      } else {
        (d as f64 * to as f64 / from as f64).round() as i64
      }
    };
    let (mut target_w, mut target_h) = match (spec_w, spec_h) {
      (Dim::Exact(w), Dim::Exact(h)) => (w, h),
      (Dim::Exact(w), Dim::Auto) => (w, scale(w, w0, h0)),
      (Dim::Auto, Dim::Exact(h)) => (scale(h, h0, w0), h),
      (Dim::Auto, Dim::Auto) => (w0, h0),
    };
    if target_w < 0 || target_h < 0 {
      return echo();
    }
    // Padding -> None never adds pixels: the result is at most the image.
    if matches!(padding, Some(Expr::Identifier(n)) if n == "None") {
      target_w = target_w.min(w0);
      target_h = target_h.min(h0);
      padding = None;
    }
    let (horizontal, vertical) = match args.get(2) {
      Some(spec) => match image_crop_sides(spec) {
        Some(sides) => sides,
        None => return echo(),
      },
      None => (0.5, 0.5),
    };

    let remove_w = *width as i64 - target_w;
    let remove_h = *height as i64 - target_h;
    let left = image_crop_low_margin(horizontal, remove_w);
    let bottom = image_crop_low_margin(vertical, remove_h);
    // The extents are removals, so they enter the padder negated.
    return Ok(
      image_pad_extents(
        &args[0],
        -left,
        -(remove_w - left),
        -bottom,
        -(remove_h - bottom),
        padding,
      )
      .unwrap_or_else(|| unevaluated("ImageCrop", all_args)),
    );
  }

  // Auto-crop: trim any uniform border that matches the (0, 0) pixel.
  let w = *width as usize;
  let h = *height as usize;
  let ch = *channels as usize;
  if w == 0 || h == 0 {
    return Ok(args[0].clone());
  }
  let corner: Vec<f64> = (0..ch).map(|c| data[c]).collect();
  // For Real32, allow one f32 ulp of tolerance against the corner.
  let tol = if matches!(image_type, ImageType::Real32) {
    f32::EPSILON as f64
  } else {
    0.0
  };
  let pixel_matches = |x: usize, y: usize| -> bool {
    let base = (y * w + x) * ch;
    (0..ch).all(|c| (data[base + c] - corner[c]).abs() <= tol)
  };
  let mut top = h;
  'top: for y in 0..h {
    for x in 0..w {
      if !pixel_matches(x, y) {
        top = y;
        break 'top;
      }
    }
  }
  if top == h {
    // The whole image matches the corner; return a 1×1 image.
    return Ok(Expr::Image {
      color_space: None,
      display_size: None,
      width: 1,
      height: 1,
      channels: *channels,
      data: Arc::new(corner),
      image_type: *image_type,
    });
  }
  let mut bottom = top;
  for y in (top..h).rev() {
    let mut found = false;
    for x in 0..w {
      if !pixel_matches(x, y) {
        bottom = y + 1;
        found = true;
        break;
      }
    }
    if found {
      break;
    }
  }
  let mut left = w;
  'left: for x in 0..w {
    for y in top..bottom {
      if !pixel_matches(x, y) {
        left = x;
        break 'left;
      }
    }
  }
  let mut right = left;
  for x in (left..w).rev() {
    let mut found = false;
    for y in top..bottom {
      if !pixel_matches(x, y) {
        right = x + 1;
        found = true;
        break;
      }
    }
    if found {
      break;
    }
  }

  let new_w = right - left;
  let new_h = bottom - top;
  let mut new_data = Vec::with_capacity(new_w * new_h * ch);
  for y in top..bottom {
    for x in left..right {
      let base = (y * w + x) * ch;
      for c in 0..ch {
        new_data.push(data[base + c]);
      }
    }
  }
  Ok(Expr::Image {
    color_space: None,
    display_size: None,
    width: new_w as u32,
    height: new_h as u32,
    channels: *channels,
    data: Arc::new(new_data),
    image_type: *image_type,
  })
}

/// The source pixel a padded position maps to under an edge-extension mode,
/// where `i` may run outside `0..len`. Returns `None` for a constant fill.
fn image_pad_source(mode: &str, i: i64, len: i64) -> Option<i64> {
  match mode {
    "Fixed" => Some(i.clamp(0, len - 1)),
    "Periodic" => Some(i.rem_euclid(len)),
    // Mirror about the edges without repeating them: a b c b a b c …
    "Reflected" if len > 1 => {
      let period = 2 * (len - 1);
      let m = i.rem_euclid(period);
      Some(if m > len - 1 { period - m } else { m })
    }
    "Reflected" => Some(0),
    // Mirror about the edges repeating them: a a b c c b a a …
    "Reversed" => {
      let period = 2 * len;
      let m = i.rem_euclid(period);
      Some(if m >= len { period - 1 - m } else { m })
    }
    _ => None,
  }
}

/// An integer padding extent (negative extents trim).
fn as_int(e: &Expr) -> Option<i64> {
  match e {
    Expr::Integer(n) => Some(*n as i64),
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => as_int(operand).map(|n| -n),
    _ => None,
  }
}

/// Read one padding extent pair `{lo, hi}`, or a scalar standing for both.
fn image_pad_extent(spec: &Expr) -> Option<(i64, i64)> {
  // A fractional extent counts its whole pixels (26.6 pads 26, -1.5
  // trims 1).
  let whole = |e: &Expr| {
    as_int(e).or_else(|| {
      crate::functions::math_ast::try_eval_to_f64(e)
        .filter(|v| v.is_finite())
        .map(|v| v.trunc() as i64)
    })
  };
  match spec {
    Expr::List(pair) if pair.len() == 2 => {
      Some((whole(&pair[0])?, whole(&pair[1])?))
    }
    other => {
      let n = whole(other)?;
      Some((n, n))
    }
  }
}

/// ImagePad[img, m] / ImagePad[img, {{left, right}, {bottom, top}}] —
/// grow (or, for negative extents, trim) an image on each side. The optional
/// third argument is the fill: a constant value, or one of the edge-extension
/// modes `"Fixed"`, `"Periodic"` and `"Reflected"`. Note that the vertical
/// pair is `{bottom, top}` while `ImageData` lists rows top-first.
pub fn image_pad_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let echo = || Ok(unevaluated("ImagePad", args));
  if args.len() < 2 || args.len() > 3 {
    return echo();
  }
  if !matches!(&args[0], Expr::Image { .. }) {
    if !matches!(&args[0], Expr::FunctionCall { name, .. }
      if matches!(name.as_str(), "Graphics" | "Graphics3D" | "Video" | "Image3D"))
    {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "ImagePad::imgvinv: Expecting an image, graphics or video instead of ",
        &args[0],
        ".",
      ));
    }
    return echo();
  }

  // `m` pads every side; `{{left, right}, {bottom, top}}` names them.
  let ((left, right), (bottom, top)) = match &args[1] {
    Expr::List(sides)
      if sides.len() == 2
        && sides.iter().any(|s| matches!(s, Expr::List(_))) =>
    {
      match (image_pad_extent(&sides[0]), image_pad_extent(&sides[1])) {
        (Some(h), Some(v)) => (h, v),
        _ => return echo(),
      }
    }
    other => match image_pad_extent(other) {
      Some((a, b)) => ((a, b), (a, b)),
      None => return echo(),
    },
  };

  // A color fills an image only with as many channels as the image has (or
  // just one, a gray level); a single-channel image takes on the color's
  // channels: gray values become RGB and existing pixels opaque.
  let color_channels = match args.get(2) {
    Some(Expr::FunctionCall { name, args: c }) => {
      match (name.as_str(), c.len()) {
        ("GrayLevel", 1) => Some(1),
        ("GrayLevel", 2) => Some(2),
        ("RGBColor" | "Hue", 3) => Some(3),
        ("RGBColor" | "Hue", 4) => Some(4),
        _ => None,
      }
    }
    _ => None,
  };
  if let (Some(n), Expr::Image { channels: 1, .. }) = (color_channels, &args[0])
    && n > 1
  {
    let promoted = promote_gray_image(&args[0], n);
    let mut promoted_args = args.to_vec();
    promoted_args[0] = promoted;
    return image_pad_ast(&promoted_args);
  }
  if let (Some(padding), Expr::Image { channels, .. }) = (args.get(2), &args[0])
    && *channels > 1
    && let Some(n) = color_channels
    && n != 1
    && n != *channels as usize
  {
    crate::emit_message(&crate::syntax::format_message_pieces(&[
      crate::syntax::MessagePiece::Text(
        "ImagePad::incpad: The specified padding value ".to_string(),
      ),
      crate::syntax::MessagePiece::Expr(padding),
      crate::syntax::MessagePiece::Text(format!(
        " is not compatible with a {channels}-channel image with Automatic color space."
      )),
    ]));
    return echo();
  }
  if let Some(image) =
    image_pad_extents(&args[0], left, right, bottom, top, args.get(2))
  {
    Ok(image)
  } else {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "ImagePad::padnull: Padding specification ",
      &args[1],
      " corresponds to an empty image.",
    ));
    echo()
  }
}

/// A single-channel image with `channels` channels: the gray value in each
/// color channel and an opaque alpha.
fn promote_gray_image(image: &Expr, channels: usize) -> Expr {
  let Expr::Image {
    color_space,
    display_size,
    width,
    height,
    data,
    image_type,
    ..
  } = image
  else {
    return image.clone();
  };
  let colors = if channels >= 3 { 3 } else { 1 };
  let alpha = channels == 2 || channels == 4;
  let mut out = Vec::with_capacity(data.len() * channels);
  for &v in data.iter() {
    for _ in 0..colors {
      out.push(v);
    }
    if alpha {
      out.push(1.0);
    }
  }
  Expr::Image {
    color_space: *color_space,
    display_size: *display_size,
    width: *width,
    height: *height,
    channels: channels as u8,
    data: Arc::new(out),
    image_type: *image_type,
  }
}

/// Grow `image` by the given per-side extents (negative extents trim), filling
/// new pixels from `padding`: an edge-extension mode, a constant value or list
/// of per-channel values, or black when absent. Returns `None` when the result
/// would be empty or the fill cannot be read.
fn image_pad_extents(
  image: &Expr,
  left: i64,
  right: i64,
  bottom: i64,
  top: i64,
  padding: Option<&Expr>,
) -> Option<Expr> {
  let Expr::Image {
    width,
    height,
    channels,
    data,
    image_type,
    ..
  } = image
  else {
    return None;
  };
  let (w, h, ch) = (*width as i64, *height as i64, *channels as usize);
  let new_w = w + left + right;
  let new_h = h + bottom + top;
  if new_w <= 0 || new_h <= 0 {
    return None;
  }

  // The fill: an extension mode, or a constant (defaulting to black).
  let mode = match padding {
    Some(Expr::String(s) | Expr::Identifier(s))
      if image_pad_source(s, 0, 1).is_some() =>
    {
      Some(s.clone())
    }
    _ => None,
  };
  let fill: Vec<f64> = match (&mode, padding) {
    (Some(_), _) | (None, None) => vec![0.0; ch],
    (None, Some(value)) => match value {
      Expr::List(items) if items.len() == ch => {
        let mut v = Vec::with_capacity(ch);
        for item in items {
          v.push(crate::functions::math_ast::try_eval_to_f64(item)?);
        }
        v
      }
      other => {
        if let Some((r, g, b, alpha)) = color_directive_to_rgb(other) {
          // A color directive fills in the image's own channel layout: gray
          // images take the luminance, and an alpha channel the directive's
          // opacity (opaque when it names none).
          match ch {
            1 => vec![(r + g + b) / 3.0],
            2 => vec![(r + g + b) / 3.0, alpha.unwrap_or(1.0)],
            3 => vec![r, g, b],
            _ => {
              let mut v = vec![r, g, b, alpha.unwrap_or(1.0)];
              v.resize(ch, 1.0);
              v
            }
          }
        } else {
          vec![crate::functions::math_ast::try_eval_to_f64(other)?; ch]
        }
      }
    },
  };

  let mut new_data = Vec::with_capacity((new_w * new_h) as usize * ch);
  for row in 0..new_h {
    // Row 0 of the output is the top, so the top extent shifts the source.
    let sy = row - top;
    for col in 0..new_w {
      let sx = col - left;
      let src = match &mode {
        Some(m) => Some((
          image_pad_source(m, sx, w).unwrap_or(0),
          image_pad_source(m, sy, h).unwrap_or(0),
        )),
        None if (0..w).contains(&sx) && (0..h).contains(&sy) => Some((sx, sy)),
        None => None,
      };
      match src {
        Some((x, y)) => {
          let base = ((y * w + x) as usize) * ch;
          new_data.extend_from_slice(&data[base..base + ch]);
        }
        None => new_data.extend_from_slice(&fill),
      }
    }
  }

  Some(Expr::Image {
    color_space: None,
    display_size: None,
    width: new_w as u32,
    height: new_h as u32,
    channels: *channels,
    data: Arc::new(new_data),
    image_type: *image_type,
  })
}

/// ImageTrim[img, {{x1,y1},{x2,y2}}] - Trim image to a coordinate region.
/// Coordinates use Wolfram's bottom-left origin system where pixel i spans [i, i+1].
/// All pixels whose interval overlaps the specified rectangle are included.
pub fn image_trim_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "ImageTrim expects exactly 2 arguments".into(),
    ));
  }

  match &args[0] {
    Expr::Image {
      width,
      height,
      channels,
      data,
      ..
    } => {
      // Parse {{x1, y1}, {x2, y2}}
      let (x1, y1, x2, y2) = match &args[1] {
        Expr::List(outer) if outer.len() == 2 => {
          let (ax, ay) = match &outer[0] {
            Expr::List(p) if p.len() == 2 => {
              (expr_to_f64(&p[0])?, expr_to_f64(&p[1])?)
            }
            _ => {
              return Ok(unevaluated("ImageTrim", args));
            }
          };
          let (bx, by) = match &outer[1] {
            Expr::List(p) if p.len() == 2 => {
              (expr_to_f64(&p[0])?, expr_to_f64(&p[1])?)
            }
            _ => {
              return Ok(unevaluated("ImageTrim", args));
            }
          };
          (ax.min(bx), ay.min(by), ax.max(bx), ay.max(by))
        }
        _ => {
          return Ok(unevaluated("ImageTrim", args));
        }
      };

      let w = *width;
      let h = *height;

      // Convert y from bottom-left origin to top-left pixel coordinates
      let top = h as f64 - y2;
      let bottom = h as f64 - y1;

      // Pixel i spans [i, i+1]. Include all pixels whose interval
      // overlaps the specified range (inclusive on boundaries).
      let first_col = (x1 - 1.0).ceil().max(0.0) as u32;
      let last_col = (x2.floor() as u32).min(w.saturating_sub(1));
      let first_row = (top - 1.0).ceil().max(0.0) as u32;
      let last_row = (bottom.floor() as u32).min(h.saturating_sub(1));

      if first_col > last_col || first_row > last_row {
        return Err(InterpreterError::EvaluationError(
          "ImageTrim: specified region is empty".into(),
        ));
      }

      let crop_w = last_col - first_col + 1;
      let crop_h = last_row - first_row + 1;

      let w_us = w as usize;
      let ch = *channels as usize;
      let mut new_data =
        Vec::with_capacity((crop_w as usize) * (crop_h as usize) * ch);
      for y in first_row..=last_row {
        for x in first_col..=last_col {
          let base = ((y as usize) * w_us + (x as usize)) * ch;
          for c in 0..ch {
            new_data.push(data[base + c]);
          }
        }
      }
      // Determine the image type from the first arm; this branch
      // already requires args[0] to be Expr::Image.
      let image_type = match &args[0] {
        Expr::Image { image_type, .. } => *image_type,
        _ => unreachable!(),
      };
      Ok(Expr::Image {
        color_space: None,
        display_size: None,
        width: crop_w,
        height: crop_h,
        channels: *channels,
        data: Arc::new(new_data),
        image_type,
      })
    }
    _ => Ok(unevaluated("ImageTrim", args)),
  }
}

// ─── Advanced functions (Phase 3) ──────────────────────────────────────────

/// EdgeDetect[image] / EdgeDetect[image, r] / EdgeDetect[image, r, t] —
/// mark the edge pixels of an image as a `"Bit"` image. This is the
/// Canny pipeline on top of `GradientFilter`'s derivative-of-Gaussian
/// gradient (shared through `plane_gradient`, so there is one gradient
/// in the codebase): thin the gradient magnitude to single-pixel ridges
/// by suppressing every pixel that a neighbor along the gradient
/// direction beats, then keep what clears the threshold. The default
/// threshold is `FindThreshold[GradientFilter[image, r]]`, the same
/// 256-bin cluster-variance split wolframscript uses; an explicit `t`
/// is compared against the gradient magnitude directly.
///
/// Trailing rules are options: `Method` picks the gradient (`"Canny"` or
/// `Automatic`, `"Sobel"`, `"ShenCastan"`; see `gradient_method`) and
/// `"StraightEdges" -> s` with `0 <= s <= 1` keeps only the edges on
/// straight lines (see `keep_straight_edges`). Any other option leaves the
/// call unevaluated.
pub fn edge_detect_ast(all_args: &[Expr]) -> Result<Expr, InterpreterError> {
  let option_start = all_args
    .iter()
    .position(|a| matches!(a, Expr::Rule { .. } | Expr::RuleDelayed { .. }))
    .unwrap_or(all_args.len());
  let (args, opts) = all_args.split_at(option_start);
  if opts
    .iter()
    .any(|o| !matches!(o, Expr::Rule { .. } | Expr::RuleDelayed { .. }))
  {
    return Ok(unevaluated("EdgeDetect", all_args));
  }
  // `"StraightEdges" -> s` is EdgeDetect's own; the rest name the gradient.
  let mut method_opts = Vec::new();
  let mut straight_edges = 0.0;
  for o in opts {
    let (Expr::Rule {
      pattern,
      replacement,
    }
    | Expr::RuleDelayed {
      pattern,
      replacement,
    }) = o
    else {
      return Ok(unevaluated("EdgeDetect", all_args));
    };
    if !matches!(pattern.as_ref(), Expr::String(k) if k == "StraightEdges") {
      method_opts.push(o.clone());
      continue;
    }
    straight_edges = match replacement.as_ref() {
      Expr::Identifier(a) if a == "Automatic" => 0.0,
      // Any number is a fraction: one outside 0 to 1 counts as the
      // nearer end.
      other => match crate::functions::math_ast::try_eval_to_f64(other) {
        Some(v) if !v.is_nan() => v.clamp(0.0, 1.0),
        _ => return Ok(unevaluated("EdgeDetect", all_args)),
      },
    };
  }
  let Some(method) = gradient_method(&method_opts) else {
    return Ok(unevaluated("EdgeDetect", all_args));
  };
  if args.is_empty() || args.len() > 3 {
    return Err(InterpreterError::EvaluationError(
      "EdgeDetect expects 1 to 3 arguments".into(),
    ));
  }

  // The range is `GradientFilter`'s radius, specified exactly as `Blur`'s
  // is: one number, or `{r_rows, r_columns}` for a different range along
  // each axis. Unlike `Blur` it is not capped at half the image.
  let Some((rows, columns)) = blur_radius_pair("EdgeDetect", args) else {
    return Ok(unevaluated("EdgeDetect", args));
  };
  let Expr::Image {
    width,
    height,
    channels,
    data,
    ..
  } = &args[0]
  else {
    unreachable!("blur_radius_pair checked for an image")
  };
  let user_threshold = match args.get(2) {
    None => None,
    Some(spec) => {
      if let Some(value) = crate::functions::math_ast::try_eval_to_f64(spec) {
        Some(value)
      } else {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "EdgeDetect::bdthr: Invalid threshold specification ",
          spec,
          ".",
        ));
        return Ok(unevaluated("EdgeDetect", args));
      }
    }
  };

  let w = *width as usize;
  let h = *height as usize;
  let ch = *channels as usize;

  // Edges are found on the luminance of the image.
  let gray: Vec<f64> = (0..w * h)
    .map(|i| {
      if ch == 1 {
        data[i]
      } else {
        let base = i * ch;
        0.299 * data[base] + 0.587 * data[base + 1] + 0.114 * data[base + 2]
      }
    })
    .collect();

  let axis_kernels = |radius: f64| GradientKernels::for_radius(method, radius);
  // The gradient of the image grown by one replicated pixel on each side:
  // non-maximum suppression samples the magnitude up to a pixel outside
  // the image, where wolframscript uses the gradient of the padded image.
  let (pw, ph) = (w + 2, h + 2);
  let padded: Vec<f64> = (0..ph * pw)
    .map(|i| {
      let (py, px) = (i / pw, i % pw);
      gray
        [py.saturating_sub(1).min(h - 1) * w + px.saturating_sub(1).min(w - 1)]
    })
    .collect();
  let (pdx, pdy) = plane_gradient(
    &padded,
    pw,
    ph,
    &axis_kernels(rows),
    &axis_kernels(columns),
  );
  let padded_magnitudes: Vec<f64> =
    (0..pw * ph).map(|i| pdx[i].hypot(pdy[i])).collect();
  let inner = |y: usize, x: usize| (y + 1) * pw + x + 1;
  let magnitudes: Vec<f64> = (0..w * h)
    .map(|i| padded_magnitudes[inner(i / w, i % w)])
    .collect();

  let threshold =
    user_threshold.unwrap_or_else(|| cluster_variance_threshold(&magnitudes));

  // Non-maximum suppression thins each ridge to one pixel: a pixel stays
  // when the magnitude one pixel ahead and one behind along the gradient
  // (interpolated bilinearly) is no larger.
  let sample = |yf: f64, xf: f64| {
    let at = |y: i64, x: i64| {
      padded_magnitudes[y.clamp(0, ph as i64 - 1) as usize * pw
        + x.clamp(0, pw as i64 - 1) as usize]
    };
    let (y0, x0) = (yf.floor(), xf.floor());
    let (fy, fx) = (yf - y0, xf - x0);
    let (y0, x0) = (y0 as i64, x0 as i64);
    at(y0, x0) * (1.0 - fy) * (1.0 - fx)
      + at(y0 + 1, x0) * fy * (1.0 - fx)
      + at(y0, x0 + 1) * (1.0 - fy) * fx
      + at(y0 + 1, x0 + 1) * fy * fx
  };
  let mut ridge = vec![false; w * h];
  for y in 0..h {
    for x in 0..w {
      let at = inner(y, x);
      let magnitude = padded_magnitudes[at];
      if magnitude <= 0.0 {
        continue;
      }
      let (ux, uy) = (pdx[at] / magnitude, pdy[at] / magnitude);
      let (cy, cx) = ((y + 1) as f64, (x + 1) as f64);
      ridge[y * w + x] = magnitude >= sample(cy + uy, cx + ux)
        && magnitude >= sample(cy - uy, cx - ux);
    }
  }

  // A connected (8-neighbor) run of ridge pixels is an edge when its
  // strongest pixel reaches the threshold; the whole run is kept.
  let mut result = vec![0.0_f64; w * h];
  let mut seen = vec![false; w * h];
  for start in 0..w * h {
    if !ridge[start] || seen[start] {
      continue;
    }
    seen[start] = true;
    let mut run = vec![start];
    let mut next = 0;
    while next < run.len() {
      let (y, x) = ((run[next] / w) as i64, (run[next] % w) as i64);
      next += 1;
      for (dy, dx) in [
        (-1, -1),
        (-1, 0),
        (-1, 1),
        (0, -1),
        (0, 1),
        (1, -1),
        (1, 0),
        (1, 1),
      ] {
        let (ny, nx) = (y + dy, x + dx);
        if ny < 0 || nx < 0 || ny >= h as i64 || nx >= w as i64 {
          continue;
        }
        let n = ny as usize * w + nx as usize;
        if ridge[n] && !seen[n] {
          seen[n] = true;
          run.push(n);
        }
      }
    }
    if run.iter().any(|&i| magnitudes[i] >= threshold) {
      for i in run {
        result[i] = 1.0;
      }
    }
  }
  if straight_edges > 0.0 {
    let gradients: Vec<(f64, f64)> = (0..w * h)
      .map(|i| {
        let at = inner(i / w, i % w);
        (pdx[at], pdy[at])
      })
      .collect();
    keep_straight_edges(&mut result, w, h, &gradients, straight_edges);
  }

  Ok(Expr::Image {
    color_space: None,
    display_size: None,
    width: *width,
    height: *height,
    channels: 1,
    data: Arc::new(result),
    image_type: ImageType::Bit,
  })
}

/// `"StraightEdges" -> s`: keep only the edge pixels that lie on a
/// straight line, found with a Hough transform. Each edge pixel votes for
/// the lines through it that run along its edge (normal to its gradient,
/// give or take `SPREAD` degrees), in an accumulator of one-degree by
/// one-pixel cells. A pixel stays when a line through it, or through a
/// pixel beside it, collected at least the fraction `s` of the strongest
/// line's votes.
fn keep_straight_edges(
  edges: &mut [f64],
  w: usize,
  h: usize,
  gradients: &[(f64, f64)],
  s: f64,
) {
  const ANGLES: i64 = 180;
  const SPREAD: i64 = 2;
  let diagonal = (w as f64).hypot(h as f64).ceil() as i64 + 1;
  let offsets = (2 * diagonal + 1) as usize;
  let directions: Vec<(f64, f64)> = (0..ANGLES)
    .map(|a| (a as f64).to_radians().sin_cos())
    .map(|(sin, cos)| (cos, sin))
    .collect();
  let cell = |i: usize, angle: usize| {
    let (cos, sin) = directions[angle];
    let offset = (i % w) as f64 * cos + (i / w) as f64 * sin;
    angle * offsets + (offset.round() as i64 + diagonal) as usize
  };
  let mut votes = vec![0_u32; ANGLES as usize * offsets];
  for i in (0..w * h).filter(|&i| edges[i] > 0.0) {
    let (gx, gy) = gradients[i];
    let normal = gy.atan2(gx).to_degrees().round() as i64;
    for d in -SPREAD..=SPREAD {
      votes[cell(i, (normal + d).rem_euclid(ANGLES) as usize)] += 1;
    }
  }
  let needed = s * f64::from(votes.iter().copied().max().unwrap_or(0));
  // A pixel on a line need not have voted for it (its own gradient turns
  // where the line steps from one pixel row to the next), and a line that
  // is not along a cell's direction crosses into the neighboring offsets.
  let on_strong_line = |i: usize| {
    (0..ANGLES as usize).any(|angle| {
      let at = cell(i, angle);
      (at - 1..=at + 1).any(|c| f64::from(votes[c]) >= needed)
    })
  };
  for i in 0..w * h {
    if edges[i] > 0.0 && !on_strong_line(i) {
      edges[i] = 0.0;
    }
  }
}

/// The threshold `FindThreshold` picks for the gradient magnitudes, so
/// `EdgeDetect` keeps the same edges wolframscript does.
fn cluster_variance_threshold(values: &[f64]) -> f64 {
  match otsu_threshold(values, ImageType::Real64, false) {
    Some(t) => crate::functions::math_ast::try_eval_to_f64(&t).unwrap_or(0.0),
    None => values.first().map_or(0.0, |v| v.max(0.0)),
  }
}

/// DominantColors[img] or DominantColors[img, n] - K-means clustering
pub fn dominant_colors_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.is_empty() {
    return Err(InterpreterError::EvaluationError(
      "DominantColors expects 1 or 2 arguments".into(),
    ));
  }

  // wolframscript checks the image argument before validating the arg
  // count, so a chain like Import[missing]; DominantColors[img, 3, "X"]
  // reports DominantColors::imginv (on $Failed) rather than ::argt.
  if !matches!(&args[0], Expr::Image { .. }) {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "DominantColors::imginv: Expecting an image or graphics instead of {",
      &args[0],
      "}.",
    ));
    return Ok(unevaluated("DominantColors", args));
  }

  if args.len() > 2 {
    return Err(InterpreterError::EvaluationError(
      "DominantColors expects 1 or 2 arguments".into(),
    ));
  }

  let n = if args.len() == 2 {
    expr_to_f64(&args[1])? as usize
  } else {
    5
  };

  match &args[0] {
    Expr::Image {
      width,
      height,
      channels,
      data,
      ..
    } => {
      let w = *width as usize;
      let h = *height as usize;
      let ch = *channels as usize;
      let num_pixels = w * h;

      // Single-channel (grayscale) image: cluster luminance values and
      // emit `GrayLevel[v]` per cluster center.
      if ch == 1 {
        let mut grays: Vec<[f64; 1]> = Vec::with_capacity(num_pixels);
        for i in 0..num_pixels {
          grays.push([data[i]]);
        }
        let k = n.min(num_pixels);
        let centers = kmeans_1d(&grays, k, 20);
        let colors: Vec<Expr> = centers
          .iter()
          .map(|c| call1("GrayLevel", Expr::Real(c[0])))
          .collect();
        return Ok(Expr::List(colors.into()));
      }

      if ch < 3 {
        return Err(InterpreterError::EvaluationError(
          "DominantColors: requires an RGB or RGBA image".into(),
        ));
      }

      // Collect RGB pixels
      let mut pixels: Vec<[f64; 3]> = Vec::with_capacity(num_pixels);
      for i in 0..num_pixels {
        let base = i * ch;
        pixels.push([data[base], data[base + 1], data[base + 2]]);
      }

      // Simple k-means
      let k = n.min(num_pixels);
      let centers = kmeans_colors(&pixels, k, 20);

      // Return as list of RGBColor[r, g, b]
      let colors: Vec<Expr> = centers
        .iter()
        .map(|c| {
          call(
            "RGBColor",
            vec![Expr::Real(c[0]), Expr::Real(c[1]), Expr::Real(c[2])],
          )
        })
        .collect();

      Ok(Expr::List(colors.into()))
    }
    _ => unreachable!("non-Image first arg handled above"),
  }
}

/// 1-D k-means for grayscale `DominantColors`. Centers are sorted in
/// ascending value order so the output list is deterministic.
fn kmeans_1d(pixels: &[[f64; 1]], k: usize, max_iters: usize) -> Vec<[f64; 1]> {
  if pixels.is_empty() || k == 0 {
    return vec![];
  }
  let step = pixels.len().max(1) / k.max(1);
  let mut centers: Vec<[f64; 1]> = (0..k)
    .map(|i| pixels[(i * step).min(pixels.len() - 1)])
    .collect();
  let mut assignments = vec![0usize; pixels.len()];

  for _ in 0..max_iters {
    let mut changed = false;
    for (i, pixel) in pixels.iter().enumerate() {
      let mut best = 0;
      let mut best_dist = f64::MAX;
      for (j, center) in centers.iter().enumerate() {
        let dist = (pixel[0] - center[0]).powi(2);
        if dist < best_dist {
          best_dist = dist;
          best = j;
        }
      }
      if assignments[i] != best {
        assignments[i] = best;
        changed = true;
      }
    }
    if !changed {
      break;
    }
    let mut sums = vec![[0.0_f64; 1]; k];
    let mut counts = vec![0usize; k];
    for (i, pixel) in pixels.iter().enumerate() {
      let c = assignments[i];
      sums[c][0] += pixel[0];
      counts[c] += 1;
    }
    for j in 0..k {
      if counts[j] > 0 {
        centers[j][0] = sums[j][0] / counts[j] as f64;
      }
    }
  }
  centers.sort_by(|a, b| {
    a[0].partial_cmp(&b[0]).unwrap_or(std::cmp::Ordering::Equal)
  });
  centers
}

/// Simple k-means for color quantization
fn kmeans_colors(
  pixels: &[[f64; 3]],
  k: usize,
  max_iters: usize,
) -> Vec<[f64; 3]> {
  if pixels.is_empty() || k == 0 {
    return vec![];
  }

  // Initialize centers by evenly sampling from pixels
  let step = pixels.len().max(1) / k.max(1);
  let mut centers: Vec<[f64; 3]> = (0..k)
    .map(|i| pixels[(i * step).min(pixels.len() - 1)])
    .collect();

  let mut assignments = vec![0usize; pixels.len()];

  for _ in 0..max_iters {
    // Assign each pixel to nearest center
    let mut changed = false;
    for (i, pixel) in pixels.iter().enumerate() {
      let mut best = 0;
      let mut best_dist = f64::MAX;
      for (j, center) in centers.iter().enumerate() {
        let dist = (pixel[0] - center[0]).powi(2)
          + (pixel[1] - center[1]).powi(2)
          + (pixel[2] - center[2]).powi(2);
        if dist < best_dist {
          best_dist = dist;
          best = j;
        }
      }
      if assignments[i] != best {
        assignments[i] = best;
        changed = true;
      }
    }

    if !changed {
      break;
    }

    // Update centers
    let mut sums = vec![[0.0_f64; 3]; k];
    let mut counts = vec![0usize; k];
    for (i, pixel) in pixels.iter().enumerate() {
      let c = assignments[i];
      sums[c][0] += pixel[0];
      sums[c][1] += pixel[1];
      sums[c][2] += pixel[2];
      counts[c] += 1;
    }
    for j in 0..k {
      if counts[j] > 0 {
        centers[j] = [
          sums[j][0] / counts[j] as f64,
          sums[j][1] / counts[j] as f64,
          sums[j][2] / counts[j] as f64,
        ];
      }
    }
  }

  centers
}

/// Replace each largest part of a pure function's `body` that does not
/// depend on the function's arguments by its value, when evaluating it once
/// is indistinguishable from evaluating it on every call: the part holds no
/// slot, calls only built-ins that functions.csv lists as `pure`, mentions
/// only protected symbols (so no user value can change between calls), and
/// its evaluation leaves the epoch alone (no message or assignment). Parts
/// held by their parent (`If` branches) and nested functions stay as they
/// are, so nothing is evaluated that the call would not evaluate.
fn hoist_pixel_invariants(
  body: &Expr,
  eval_fn: &dyn Fn(&Expr) -> Result<Expr, InterpreterError>,
) -> Result<Expr, InterpreterError> {
  fn invariant(e: &Expr) -> bool {
    match e {
      Expr::Integer(_)
      | Expr::BigInteger(_)
      | Expr::Real(_)
      | Expr::BigFloat(..)
      | Expr::String(_)
      | Expr::Image { .. } => true,
      Expr::Identifier(s) => {
        crate::evaluator::pattern_matching::is_symbol_protected(s)
      }
      Expr::List(items) => items.iter().all(invariant),
      Expr::FunctionCall { name, args } => {
        crate::evaluator::is_pure_builtin(name)
          && crate::evaluator::pattern_matching::is_symbol_protected(name)
          && !matches!(name.as_str(), "Slot" | "SlotSequence")
          && args.iter().all(invariant)
      }
      Expr::BinaryOp { left, right, .. } => invariant(left) && invariant(right),
      Expr::UnaryOp { operand, .. } => invariant(operand),
      _ => false,
    }
  }
  let hoist = |e: &Expr| hoist_pixel_invariants(e, eval_fn);
  match body {
    Expr::FunctionCall { .. }
    | Expr::BinaryOp { .. }
    | Expr::UnaryOp { .. }
      if invariant(body) =>
    {
      let before = crate::epoch::current_epoch();
      let value = eval_fn(body)?;
      Ok(if crate::epoch::current_epoch() == before {
        value
      } else {
        body.clone()
      })
    }
    Expr::FunctionCall { name, args } => {
      let attrs = crate::evaluator::get_builtin_attributes(name);
      let holds = [
        crate::evaluator::Attributes::HoldAll,
        crate::evaluator::Attributes::HoldAllComplete,
        crate::evaluator::Attributes::HoldFirst,
        crate::evaluator::Attributes::HoldRest,
      ]
      .into_iter()
      .any(|a| attrs.contains(a) || crate::func_attrs_contains(name, a));
      if holds {
        return Ok(body.clone());
      }
      let args = args.iter().map(hoist).collect::<Result<Vec<_>, _>>()?;
      Ok(Expr::FunctionCall {
        name: name.clone(),
        args: args.into(),
      })
    }
    Expr::List(items) => Ok(Expr::List(
      items
        .iter()
        .map(hoist)
        .collect::<Result<Vec<_>, _>>()?
        .into(),
    )),
    // `And` and `Or` stop at the first deciding operand, so the operands
    // after it must not be evaluated in advance.
    Expr::BinaryOp {
      op: crate::syntax::BinaryOperator::And | crate::syntax::BinaryOperator::Or,
      ..
    } => Ok(body.clone()),
    Expr::BinaryOp { op, left, right } => Ok(Expr::BinaryOp {
      op: *op,
      left: Box::new(hoist(left)?),
      right: Box::new(hoist(right)?),
    }),
    Expr::UnaryOp { op, operand } => Ok(Expr::UnaryOp {
      op: *op,
      operand: Box::new(hoist(operand)?),
    }),
    _ => Ok(body.clone()),
  }
}

/// ImageApply[f, img] — apply f to each pixel. Grayscale images pass
/// the scalar pixel value as f's single argument. Multi-channel images
/// pass the channel list (as a List) as f's single argument; if f
/// returns a list, the output keeps that channel count, otherwise the
/// output is single-channel (grayscale).
///
/// ImageApply[f, img, Masking -> mask] restricts `f` to the pixels
/// selected by `mask`; every other pixel passes through unchanged.
pub fn image_apply_ast(
  args: &[Expr],
  eval_fn: &dyn Fn(&Expr) -> Result<Expr, InterpreterError>,
) -> Result<Expr, InterpreterError> {
  if args.len() < 2 {
    return Err(InterpreterError::EvaluationError(
      "ImageApply expects 2 or 3 arguments".into(),
    ));
  }

  // A pure function's parts that do not depend on the pixel are evaluated
  // once, not once per pixel: `Max[ImageData[img]]` in a normalizing
  // `#/Max[ImageData[img]] &` would otherwise rescan the image per pixel.
  let hoisted = match &args[0] {
    Expr::Function { body } => Some(Expr::Function {
      body: Box::new(hoist_pixel_invariants(body, eval_fn)?),
    }),
    _ => None,
  };
  let func = hoisted.as_ref().unwrap_or(&args[0]);
  // Any function: a pure function, a symbol, an InterpolatingFunction, ….
  let apply = |arg: Expr| -> Result<Expr, InterpreterError> {
    match func {
      Expr::Function { body } => {
        eval_fn(&crate::syntax::substitute_slots(body, &[arg]))
      }
      _ => crate::evaluator::function_application::apply_function_to_arg(
        func, &arg,
      ),
    }
  };

  let Expr::Image {
    color_space,
    display_size: _,
    width,
    height,
    channels,
    data,
    image_type,
  } = &args[1]
  else {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "ImageApply::arg2: The argument ",
      &args[1],
      " should be an image or a list of \
       commensurate images.",
    ));
    return Ok(unevaluated("ImageApply", args));
  };
  let ch = *channels as usize;
  let w = *width as usize;
  let h = *height as usize;
  let num_pixels = w * h;

  // Options: `Masking -> region` and `Interleaving -> False` (f sees each
  // channel value on its own instead of the list of a pixel's channels).
  let mut mask: Option<Vec<bool>> = None;
  let mut interleaving = true;
  for opt in &args[2..] {
    let unknown_option = |name: &Expr| {
      crate::emit_message(&crate::syntax::format_message_pieces(&[
        crate::syntax::MessagePiece::Text(
          "ImageApply::optx: Unknown option ".to_string(),
        ),
        crate::syntax::MessagePiece::Expr(name),
        crate::syntax::MessagePiece::Text(" in ".to_string()),
        crate::syntax::MessagePiece::Expr(&unevaluated("ImageApply", args)),
        crate::syntax::MessagePiece::Text(".".to_string()),
      ]));
      Ok(unevaluated("ImageApply", args))
    };
    let Expr::Rule {
      pattern,
      replacement,
    } = opt
    else {
      return unknown_option(opt);
    };
    match pattern.as_ref() {
      Expr::Identifier(s) if s == "Masking" => {
        mask = resolve_mask(replacement, w, h)?;
      }
      Expr::Identifier(s) if s == "Interleaving" => {
        interleaving =
          !matches!(replacement.as_ref(), Expr::Identifier(v) if v == "False");
      }
      other => return unknown_option(other),
    }
  }
  // Without interleaving a pixel's channels are mapped one value at a time.
  let apply = |arg: Expr| -> Result<Expr, InterpreterError> {
    match &arg {
      Expr::List(values) if !interleaving => Ok(Expr::List(
        values
          .iter()
          .map(|v| apply(v.clone()))
          .collect::<Result<Vec<_>, _>>()?
          .into(),
      )),
      _ => apply(arg),
    }
  };
  let included = |i: usize| -> bool { mask.as_ref().is_none_or(|m| m[i]) };

  // For Real32 images, snap pixel values to their f32 representation
  // before passing them to f. wolframscript's image arithmetic is done
  // in f32 throughout; without the snap, a function like `#^2 &` would
  // square the f64 value and round differently on the way back into the
  // f32 buffer.
  let is_real32 = matches!(image_type, ImageType::Real32);
  let snap = |v: f64| -> f64 { if is_real32 { (v as f32) as f64 } else { v } };

  // A grayscale pixel is passed to `f` as a bare scalar; a multi-channel
  // pixel is passed as a List of its channel values. Either shape of `f`
  // may return a scalar (grayscale output) or a List (multi-channel
  // output) independent of the input shape — e.g. a grayscale mask image
  // colorized by a function returning `{r, g, b}` per pixel, as a
  // Demonstrations Project puzzle-reveal pattern does. So the output
  // channel count is probed from the first result rather than assumed
  // from the input.
  let pixel_input = |i: usize| -> Expr {
    if ch == 1 {
      return Expr::Real(snap(data[i]));
    }
    let base = i * ch;
    Expr::List(
      (0..ch)
        .map(|c| Expr::Real(snap(data[base + c])))
        .collect::<Vec<_>>()
        .into(),
    )
  };

  // A result that is no number or list of numbers is `bdf`, naming the
  // pixel value `f` was applied to.
  let numeric = |r: &Expr| match r {
    Expr::List(vs) => vs.iter().all(|v| expr_to_f64(v).is_ok()),
    other => expr_to_f64(other).is_ok(),
  };
  let bad_function = |input: &Expr| {
    crate::emit_message(&crate::syntax::format_message_pieces(&[
      crate::syntax::MessagePiece::Text(
        "ImageApply::bdf: Applying ".to_string(),
      ),
      crate::syntax::MessagePiece::Expr(&args[0]),
      crate::syntax::MessagePiece::Text(" to ".to_string()),
      crate::syntax::MessagePiece::Expr(input),
      crate::syntax::MessagePiece::Text(
        " does not yield a number or list of numbers.".to_string(),
      ),
    ]));
    Ok(unevaluated("ImageApply", args))
  };

  // Probe the first *included* pixel to determine the output channel
  // count, scanning from the bottom row up as wolframscript does. An image
  // masked out everywhere has nothing to probe, so it keeps the source
  // channel count.
  let first_included = (0..h)
    .rev()
    .flat_map(|r| (0..w).map(move |c| r * w + c))
    .find(|&i| included(i));
  let first_result =
    first_included.map(|i| apply(pixel_input(i))).transpose()?;
  if let (Some(i), Some(r)) = (first_included, &first_result)
    && !numeric(r)
  {
    return bad_function(&probe_input(pixel_input(i), interleaving));
  }
  let out_ch = match &first_result {
    Some(Expr::List(vs)) => vs.len(),
    Some(_) => 1,
    None => ch,
  };
  if first_result.is_some() && out_ch == 0 {
    return Err(InterpreterError::EvaluationError(
      "ImageApply: function returned an empty list".into(),
    ));
  }

  let push_result =
    |result: &Expr, dst: &mut Vec<f64>| -> Result<(), InterpreterError> {
      match result {
        Expr::List(vs) => {
          for v in vs {
            dst.push(expr_to_f64(v)?);
          }
        }
        other => dst.push(expr_to_f64(other)?),
      }
      Ok(())
    };

  let mut new_data: Vec<f64> = Vec::with_capacity(num_pixels * out_ch);
  for i in 0..num_pixels {
    if !included(i) {
      // Masked-out pixels pass through unchanged. If `f` changes the
      // channel count for included pixels, reuse the last source
      // channel to pad rather than fail on this rare combination.
      let base = i * ch;
      for c in 0..out_ch {
        new_data.push(data[base + c.min(ch - 1)]);
      }
      continue;
    }
    if first_included == Some(i) {
      push_result(first_result.as_ref().unwrap(), &mut new_data)?;
    } else {
      let result = apply(pixel_input(i))?;
      if !numeric(&result) {
        return bad_function(&probe_input(pixel_input(i), interleaving));
      }
      push_result(&result, &mut new_data)?;
    }
  }

  // The result stays in the source's color space (an HSB image mapped
  // through `f` is still HSB) unless `f` changed the channel count.
  Ok(Expr::Image {
    color_space: if out_ch == ch { *color_space } else { None },
    display_size: None,
    width: *width,
    height: *height,
    channels: out_ch as u8,
    data: Arc::new(new_data),
    image_type: *image_type,
  })
}

/// The value `f` was applied to first for a pixel: the pixel itself, or
/// its first channel value without interleaving.
fn probe_input(pixel: Expr, interleaving: bool) -> Expr {
  match &pixel {
    Expr::List(values) if !interleaving && !values.is_empty() => {
      values[0].clone()
    }
    _ => pixel,
  }
}

/// Extract `(r, g, b, optional_alpha)` from a color directive (RGBColor
/// or GrayLevel). Returns None for anything else, including named
/// constants that haven't already been resolved to RGBColor.
pub(crate) fn color_directive_to_rgb(
  e: &Expr,
) -> Option<(f64, f64, f64, Option<f64>)> {
  let Expr::FunctionCall { name, args } = e else {
    return None;
  };
  // The channels packed in one list (`RGBColor[{r, g, b}]`) are the same
  // color.
  if let [Expr::List(channels)] = args.as_slice()
    && !channels.is_empty()
  {
    return color_directive_to_rgb(&call(name, channels.to_vec()));
  }
  let to_f = |x: &Expr| -> Option<f64> {
    crate::functions::math_ast::try_eval_to_f64(x)
  };
  match name.as_str() {
    "RGBColor" if args.len() == 3 => {
      Some((to_f(&args[0])?, to_f(&args[1])?, to_f(&args[2])?, None))
    }
    "RGBColor" if args.len() == 4 => Some((
      to_f(&args[0])?,
      to_f(&args[1])?,
      to_f(&args[2])?,
      Some(to_f(&args[3])?),
    )),
    "GrayLevel" if args.len() == 1 => {
      let v = to_f(&args[0])?;
      Some((v, v, v, None))
    }
    "GrayLevel" if args.len() == 2 => {
      let v = to_f(&args[0])?;
      Some((v, v, v, Some(to_f(&args[1])?)))
    }
    // Hue[h] uses full saturation and brightness; Hue[h, s, b(, a)] is the
    // general HSB form.
    "Hue" if args.len() == 1 => {
      let (r, g, b) = hsv_to_rgb(to_f(&args[0])?, 1.0, 1.0);
      Some((r, g, b, None))
    }
    "Hue" if args.len() == 3 || args.len() == 4 => {
      let (r, g, b) =
        hsv_to_rgb(to_f(&args[0])?, to_f(&args[1])?, to_f(&args[2])?);
      let alpha = if args.len() == 4 {
        Some(to_f(&args[3])?)
      } else {
        None
      };
      Some((r, g, b, alpha))
    }
    // `LABColor[l, a, b(, alpha)]` (scaled by 1/100, D50),
    // `LCHColor[l, c, h(, alpha)]` (its polar form, `h` in turns),
    // `LUVColor[l, u, v(, alpha)]` (scaled by 1/100, D50) and
    // `XYZColor[x, y, z(, alpha)]` (D50), back to sRGB.
    "LABColor" | "LCHColor" | "LUVColor" | "XYZColor"
      if args.len() == 3 || args.len() == 4 =>
    {
      let (p, q, t) = (to_f(&args[0])?, to_f(&args[1])?, to_f(&args[2])?);
      let (r, g, b) = match name.as_str() {
        "LABColor" => lab_to_srgb(p, q, t),
        "LCHColor" => {
          let angle = std::f64::consts::TAU * t;
          lab_to_srgb(p, q * angle.cos(), q * angle.sin())
        }
        "LUVColor" => luv_to_srgb(p, q, t),
        _ => xyz_d50_to_srgb(p, q, t),
      };
      let alpha = if args.len() == 4 {
        Some(to_f(&args[3])?)
      } else {
        None
      };
      Some((r, g, b, alpha))
    }
    // `CMYKColor[c, m, y]` leaves out the black channel, which is then 0.
    "CMYKColor" if (3..=5).contains(&args.len()) => {
      let c = to_f(&args[0])?;
      let m = to_f(&args[1])?;
      let y = to_f(&args[2])?;
      let k = match args.get(3) {
        Some(k) => to_f(k)?,
        None => 0.0,
      };
      let r = (1.0 - c) * (1.0 - k);
      let g = (1.0 - m) * (1.0 - k);
      let b = (1.0 - y) * (1.0 - k);
      let alpha = if args.len() == 5 {
        Some(to_f(&args[4])?)
      } else {
        None
      };
      Some((r, g, b, alpha))
    }
    _ => None,
  }
}

/// The pixels of an image as they are displayed: an HSB or CMYK image is
/// decoded to RGB (keeping an HSBA alpha channel), anything else is shown as
/// stored. Returns the channel count of the returned data.
pub fn rgb_pixels<'a>(
  color_space: Option<&str>,
  channels: u8,
  data: &'a [f64],
) -> (u8, Cow<'a, [f64]>) {
  if color_space == Some("Automatic") && channels >= 4 {
    return (3, Cow::Owned(spectral_rgb(data, channels as usize, false)));
  }
  let ch = channels as usize;
  let (is_cmyk, has_alpha) = match (color_space, ch) {
    (Some("HSB"), 3) => (false, false),
    (Some("HSB"), 4) => (false, true),
    (Some("CMYK"), 4) => (true, false),
    _ => return (channels, Cow::Borrowed(data)),
  };
  let mut rgb = Vec::with_capacity(data.len());
  for px in data.chunks_exact(ch) {
    let (r, g, b) = if is_cmyk {
      let k = 1.0 - px[3];
      ((1.0 - px[0]) * k, (1.0 - px[1]) * k, (1.0 - px[2]) * k)
    } else {
      hsv_to_rgb(px[0], px[1], px[2])
    };
    rgb.extend_from_slice(&[r, g, b]);
    if has_alpha {
      rgb.push(px[3]);
    }
  }
  (if has_alpha { 4 } else { 3 }, Cow::Owned(rgb))
}

/// Convert untagged spectral bands to RGB, shared by display and ColorConvert.
fn spectral_rgb(data: &[f64], n: usize, single: bool) -> Vec<f64> {
  let red = n / 3;
  let blue = (n as f64 / 3.0).round() as usize;
  let green = n - red - blue;
  let mut rgb = Vec::with_capacity(data.len() / n * 3);
  for px in data.chunks_exact(n) {
    let mut start = 0;
    for size in [red, green, blue] {
      let group = &px[start..start + size];
      rgb.push(if single {
        (group.iter().map(|v| *v as f32).sum::<f32>() / size as f32) as f64
      } else {
        group.iter().sum::<f64>() / size as f64
      });
      start += size;
    }
  }
  rgb
}

/// HSB/HSV → RGB. `h`, `s`, `v` in [0, 1]; the hue wraps modulo 1.
fn hsv_to_rgb(h: f64, s: f64, v: f64) -> (f64, f64, f64) {
  let h6 = h.rem_euclid(1.0) * 6.0;
  let i = h6.floor();
  let f = h6 - i;
  let p = v * (1.0 - s);
  let q = v * (1.0 - s * f);
  let t = v * (1.0 - s * (1.0 - f));
  match (i as i64) % 6 {
    0 => (v, t, p),
    1 => (q, v, p),
    2 => (p, v, t),
    3 => (p, q, v),
    4 => (t, p, v),
    _ => (v, p, q),
  }
}

/// RGB → HSB/HSV, each component in [0, 1].
pub(crate) fn rgb_to_hsv(r: f64, g: f64, b: f64) -> (f64, f64, f64) {
  let max = r.max(g).max(b);
  let min = r.min(g).min(b);
  let delta = max - min;
  let v = max;
  let s = if max == 0.0 { 0.0 } else { delta / max };
  let h = if delta == 0.0 {
    0.0
  } else if max == r {
    (((g - b) / delta).rem_euclid(6.0)) / 6.0
  } else if max == g {
    ((b - r) / delta + 2.0) / 6.0
  } else {
    ((r - g) / delta + 4.0) / 6.0
  };
  (h, s, v)
}

/// RGB → CMYK, each component in [0, 1].
fn rgb_to_cmyk(r: f64, g: f64, b: f64) -> (f64, f64, f64, f64) {
  let k = 1.0 - r.max(g).max(b);
  if (1.0 - k).abs() < 1e-12 {
    (0.0, 0.0, 0.0, k)
  } else {
    (
      (1.0 - r - k) / (1.0 - k),
      (1.0 - g - k) / (1.0 - k),
      (1.0 - b - k) / (1.0 - k),
      k,
    )
  }
}

/// ColorConvert[img, "Grayscale"] - Convert between color spaces
/// The static name a converted image records as its color space, or `None`
/// for one that is not named.
fn color_space_tag(space: &str) -> Option<&'static str> {
  Some(match space {
    "Grayscale" => "Grayscale",
    "RGB" => "RGB",
    "CMYK" => "CMYK",
    "HSB" | "Hue" => "HSB",
    "LAB" => "LAB",
    "LCH" => "LCH",
    "LUV" => "LUV",
    "XYZ" => "XYZ",
    _ => return None,
  })
}

/// The same image, recorded as being in `tag`'s color space.
fn retag(image: &Expr, tag: Option<&'static str>) -> Expr {
  match image {
    Expr::Image {
      width,
      height,
      channels,
      data,
      image_type,
      ..
    } => Expr::Image {
      color_space: tag,
      display_size: None,
      width: *width,
      height: *height,
      channels: *channels,
      data: data.clone(),
      image_type: *image_type,
    },
    other => other.clone(),
  }
}

pub fn color_convert_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "ColorConvert expects exactly 2 arguments".into(),
    ));
  }

  let target_space = match &args[1] {
    Expr::String(s) => s.as_str(),
    Expr::Identifier(s) => s.as_str(),
    _ => {
      return Err(InterpreterError::EvaluationError(
        "ColorConvert: second argument must be a color space string".into(),
      ));
    }
  };
  // Wolfram accepts color-space names case-insensitively — older notebooks
  // commonly write "GrayScale" — so normalize to the canonical spelling.
  // The color-directive heads name their spaces too ("RGBColor" is RGB,
  // "GrayLevel" is Grayscale, …), as in wolframscript.
  let target_space = if target_space.eq_ignore_ascii_case("grayscale")
    || target_space == "GrayLevel"
  {
    "Grayscale"
  } else if target_space.eq_ignore_ascii_case("rgb")
    || target_space == "RGBColor"
  {
    "RGB"
  } else if target_space.eq_ignore_ascii_case("cmyk")
    || target_space == "CMYKColor"
  {
    "CMYK"
  } else if target_space.eq_ignore_ascii_case("hsb") {
    "HSB"
  } else if target_space.eq_ignore_ascii_case("hue") {
    "Hue"
  } else if target_space == "LABColor" {
    "LAB"
  } else if target_space == "XYZColor" {
    "XYZ"
  } else if target_space == "LCHColor" {
    "LCH"
  } else if target_space == "LUVColor" {
    "LUV"
  } else {
    target_space
  };

  // A list of colors converts each one.
  if let Expr::List(items) = &args[0]
    && !items.is_empty()
    && items.iter().all(|c| color_directive_to_rgb(c).is_some())
  {
    return items
      .iter()
      .map(|c| color_convert_ast(&[c.clone(), args[1].clone()]))
      .collect::<Result<Vec<_>, _>>()
      .map(|v| Expr::List(v.into()));
  }

  // Color directives: RGBColor[r, g, b(, a)] / GrayLevel[v(, a)].
  // Conversion preserves the alpha channel when present. GrayLevel
  // input to "Grayscale" stays as the same single value (no luminance
  // round-trip that would introduce f64 error).
  let is_graylevel = matches!(
    &args[0],
    Expr::FunctionCall { name, .. } if name == "GrayLevel"
  );
  if let Some(rgb) = color_directive_to_rgb(&args[0]) {
    let (r, g, b, alpha) = rgb;
    match target_space {
      "Grayscale" => {
        let lum = if is_graylevel {
          r
        } else {
          0.299 * r + 0.587 * g + 0.114 * b
        };
        let mut gargs = vec![Expr::Real(lum)];
        if let Some(a) = alpha {
          gargs.push(Expr::Real(a));
        }
        return Ok(call("GrayLevel", gargs));
      }
      "RGB" => {
        // A color outside the sRGB gamut clips to it.
        let clip = |c: f64| Expr::Real(c.clamp(0.0, 1.0));
        let mut rargs = vec![clip(r), clip(g), clip(b)];
        if let Some(a) = alpha {
          rargs.push(Expr::Real(a));
        }
        return Ok(call("RGBColor", rargs));
      }
      "CMYK" => {
        let (c, m, y, k) = rgb_to_cmyk(r, g, b);
        let mut cargs =
          vec![Expr::Real(c), Expr::Real(m), Expr::Real(y), Expr::Real(k)];
        if let Some(a) = alpha {
          cargs.push(Expr::Real(a));
        }
        return Ok(call("CMYKColor", cargs));
      }
      // "HSB" produces the Hue[h, s, b(, a)] directive.
      "HSB" | "Hue" => {
        let (h, s, v) = rgb_to_hsv(r, g, b);
        let mut hargs = vec![Expr::Real(h), Expr::Real(s), Expr::Real(v)];
        if let Some(a) = alpha {
          hargs.push(Expr::Real(a));
        }
        return Ok(call("Hue", hargs));
      }
      "LAB" | "XYZ" => {
        let (p, q, t) = if target_space == "LAB" {
          srgb_to_lab(r, g, b)
        } else {
          linear_rgb_to_xyz_d50(
            srgb_to_linear(r),
            srgb_to_linear(g),
            srgb_to_linear(b),
          )
        };
        let mut cargs = vec![Expr::Real(p), Expr::Real(q), Expr::Real(t)];
        if let Some(a) = alpha {
          cargs.push(Expr::Real(a));
        }
        let head = if target_space == "LAB" {
          "LABColor"
        } else {
          "XYZColor"
        };
        return Ok(call(head, cargs));
      }
      _ => {}
    }
  }
  if !matches!(
    target_space,
    "Grayscale"
      | "RGB"
      | "CMYK"
      | "HSB"
      | "Hue"
      | "LAB"
      | "XYZ"
      | "LCH"
      | "LUV"
  ) {
    crate::emit_message(&format!(
      "ColorConvert::imgcstype: {target_space} is an invalid color space specification."
    ));
    return Ok(unevaluated("ColorConvert", args));
  }

  // An HSB or CMYK source is first decoded to RGB, so every target below
  // starts from RGB (or gray) pixels; converting to its own space is a no-op.
  let decoded;
  let source = match &args[0] {
    Expr::Image {
      color_space: Some(space @ ("HSB" | "CMYK")),
      width,
      height,
      channels,
      data,
      image_type,
      ..
    } => {
      if color_space_tag(target_space) == Some(*space) {
        return Ok(args[0].clone());
      }
      match rgb_pixels(Some(space), *channels, data) {
        (out_ch, Cow::Owned(rgb)) => {
          decoded = Expr::Image {
            color_space: Some("RGB"),
            display_size: None,
            width: *width,
            height: *height,
            channels: out_ch,
            data: Arc::new(rgb),
            image_type: *image_type,
          };
          &decoded
        }
        _ => &args[0],
      }
    }
    other => other,
  };

  // An image of four or more channels without a color space is read as a
  // spectrum: its channels fall into three consecutive groups of
  // Floor[n/3], n - Floor[n/3] - Round[n/3] and Round[n/3] channels whose
  // means are the red, green and blue components.
  if let Expr::Image {
    color_space: None | Some("Automatic"),
    width,
    height,
    channels,
    data,
    image_type,
    ..
  } = source
    && *channels >= 4
  {
    let rgb = spectral_rgb(
      data,
      *channels as usize,
      matches!(image_type, ImageType::Real32),
    );
    let mut regrouped = args.to_vec();
    regrouped[0] = Expr::Image {
      color_space: Some("RGB"),
      display_size: None,
      width: *width,
      height: *height,
      channels: 3,
      data: Arc::new(rgb),
      image_type: *image_type,
    };
    return color_convert_ast(&regrouped);
  }

  match source {
    Expr::Image {
      color_space: _,
      display_size: _,
      width,
      height,
      channels,
      data,
      image_type,
    } => {
      let w = *width as usize;
      let h = *height as usize;
      let ch = *channels as usize;
      // The converted image carries the space it was converted to.
      let tag = color_space_tag(target_space);

      match target_space {
        "Grayscale" => {
          if ch == 1 {
            return Ok(retag(source, tag)); // Already grayscale
          }
          let mut new_data = Vec::with_capacity(w * h);
          for i in 0..(w * h) {
            let base = i * ch;
            let lum = 0.299 * data[base]
              + 0.587 * data[base + 1]
              + 0.114 * data[base + 2];
            new_data.push(lum);
          }
          Ok(Expr::Image {
            color_space: tag,
            display_size: None,
            width: *width,
            height: *height,
            channels: 1,
            data: Arc::new(new_data),
            image_type: *image_type,
          })
        }
        "RGB" => {
          if ch == 3
            || (ch == 4
              && matches!(
                source,
                Expr::Image {
                  color_space: Some("RGB"),
                  ..
                }
              ))
          {
            return Ok(retag(source, tag)); // Already RGB
          }
          if ch == 1 {
            // Grayscale → RGB
            let mut new_data = Vec::with_capacity(w * h * 3);
            for &v in data.iter() {
              new_data.push(v);
              new_data.push(v);
              new_data.push(v);
            }
            Ok(Expr::Image {
              color_space: tag,
              display_size: None,
              width: *width,
              height: *height,
              channels: 3,
              data: Arc::new(new_data),
              image_type: *image_type,
            })
          } else if ch == 4 {
            // RGBA → RGB (drop alpha)
            let mut new_data = Vec::with_capacity(w * h * 3);
            for i in 0..(w * h) {
              let base = i * 4;
              new_data.push(data[base]);
              new_data.push(data[base + 1]);
              new_data.push(data[base + 2]);
            }
            Ok(Expr::Image {
              color_space: tag,
              display_size: None,
              width: *width,
              height: *height,
              channels: 3,
              data: Arc::new(new_data),
              image_type: *image_type,
            })
          } else {
            Err(InterpreterError::EvaluationError(
              "ColorConvert: unsupported channel count".into(),
            ))
          }
        }
        // "HSB" and "CMYK" are per-pixel recodings of the RGB triple, so
        // they share `rgb_to_hsv` / `rgb_to_cmyk` with the color-directive
        // branch above. A grayscale source is read as the RGB gray it
        // stands for; an alpha channel rides along unchanged, matching
        // Wolfram's HSBA/CMYKA images.
        "HSB" | "Hue" | "CMYK" => {
          if ch != 1 && ch != 3 && ch != 4 {
            return Err(InterpreterError::EvaluationError(
              "ColorConvert: unsupported channel count".into(),
            ));
          }
          let has_alpha = ch == 4;
          let out_ch = if target_space == "CMYK" { 4 } else { 3 };
          let total = out_ch + usize::from(has_alpha);
          let mut new_data = Vec::with_capacity(w * h * total);
          for i in 0..(w * h) {
            let base = i * ch;
            let (r, g, b) = if ch == 1 {
              (data[base], data[base], data[base])
            } else {
              (data[base], data[base + 1], data[base + 2])
            };
            if target_space == "CMYK" {
              let (c, m, y, k) = rgb_to_cmyk(r, g, b);
              new_data.extend_from_slice(&[c, m, y, k]);
            } else {
              let (hue, s, v) = rgb_to_hsv(r, g, b);
              new_data.extend_from_slice(&[hue, s, v]);
            }
            if has_alpha {
              new_data.push(data[base + 3]);
            }
          }
          Ok(Expr::Image {
            color_space: tag,
            display_size: None,
            width: *width,
            height: *height,
            channels: total as u8,
            data: Arc::new(new_data),
            image_type: *image_type,
          })
        }
        _ => Err(InterpreterError::EvaluationError(format!(
          "ColorConvert: unsupported color space \"{target_space}\""
        ))),
      }
    }
    // Anything else (a symbol, a non-color expression) is reported and the
    // call stays unevaluated, as in wolframscript.
    other => {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "ColorConvert::ccvinput: ",
        other,
        " should be a valid image, a color directive, a list of machine-sized real numbers of length up to 5 or a list of such objects.",
      ));
      Ok(unevaluated("ColorConvert", args))
    }
  }
}

/// ImageCompose[img, overlay] / ImageCompose[img, {overlay, α}] —
/// overlay an image on top of img, centered. The output has the same
/// dimensions, channel count and image type as `img`. With an alpha
/// argument, the overlapping region is blended as (1 - α)*bg + α*ov;
/// without one the overlay replaces the background pixels.
/// A position spec of `ImageCompose` — `{x, y}` in image coordinates (origin
/// bottom-left), or the names `Left`/`Right`/`Center` and `Bottom`/`Top`
/// (alone for one axis, or in an `{x, y}` pair) — resolved against an image
/// of the given size.
fn image_compose_position(spec: &Expr, w: f64, h: f64) -> Option<(f64, f64)> {
  let axis = |e: &Expr, len: f64, low: &str, high: &str| -> Option<f64> {
    match e {
      Expr::Identifier(n) | Expr::String(n) => match n.as_str() {
        "Center" => Some(len / 2.0),
        n if n == low => Some(0.0),
        n if n == high => Some(len),
        _ => None,
      },
      other => crate::functions::math_ast::try_eval_to_f64(other),
    }
  };
  match spec {
    // Scaled[{sx, sy}]: fractions of the image's width and height.
    Expr::FunctionCall { name, args }
      if name == "Scaled" && args.len() == 1 =>
    {
      let Expr::List(p) = &args[0] else {
        return None;
      };
      if p.len() != 2 {
        return None;
      }
      let f = crate::functions::math_ast::try_eval_to_f64;
      Some((f(&p[0])? * w, f(&p[1])? * h))
    }
    Expr::List(p) if p.len() == 2 => Some((
      axis(&p[0], w, "Left", "Right")?,
      axis(&p[1], h, "Bottom", "Top")?,
    )),
    Expr::Identifier(n) | Expr::String(n) => match n.as_str() {
      "Center" => Some((w / 2.0, h / 2.0)),
      "Left" => Some((0.0, h / 2.0)),
      "Right" => Some((w, h / 2.0)),
      "Bottom" => Some((w / 2.0, 0.0)),
      "Top" => Some((w / 2.0, h)),
      _ => None,
    },
    _ => None,
  }
}

pub fn image_compose_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() < 2 || args.len() > 5 {
    return Err(InterpreterError::EvaluationError(
      "ImageCompose expects 2 to 5 arguments".into(),
    ));
  }
  // ImageCompose[image, overlay, pos, opos, {a, b, c}]: the Porter–Duff
  // weights of the overlay-only, image-only and overlapping parts; the
  // default {1, 1, 1} draws the overlay over the image.
  let operator = match args.get(4) {
    None => (1.0, 1.0, 1.0),
    Some(Expr::List(w)) if w.len() == 3 => {
      let f = crate::functions::math_ast::try_eval_to_f64;
      match (f(&w[0]), f(&w[1]), f(&w[2])) {
        (Some(a), Some(b), Some(c)) => (a, b, c),
        _ => return Ok(unevaluated("ImageCompose", args)),
      }
    }
    Some(_) => return Ok(unevaluated("ImageCompose", args)),
  };

  // Parse the overlay spec: either an Image, or {Image, α}.
  let (overlay_expr, alpha) = match &args[1] {
    Expr::List(items)
      if items.len() == 2
        && let Some(a) =
          crate::functions::math_ast::try_eval_to_f64(&items[1]) =>
    {
      (&items[0], Some(a))
    }
    _ => (&args[1], None),
  };
  // A graphic on either side is rasterized first, as wolframscript does.
  let base_raster;
  let base: &Expr = match &args[0] {
    Expr::Image { .. } => &args[0],
    other => match coerce_graphics_to_image(other) {
      Some(img) => {
        base_raster = img;
        &base_raster
      }
      None => &args[0],
    },
  };
  let overlay_raster;
  let overlay_expr: &Expr = match overlay_expr {
    Expr::Image { .. } => overlay_expr,
    other => match coerce_graphics_to_image(other) {
      Some(img) => {
        overlay_raster = img;
        &overlay_raster
      }
      None => overlay_expr,
    },
  };
  if !matches!(base, Expr::Image { .. })
    || !matches!(overlay_expr, Expr::Image { .. })
  {
    let bad = if matches!(base, Expr::Image { .. }) {
      overlay_expr
    } else {
      base
    };
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "ImageCompose::imginv: Expecting an image or graphics instead of ",
      bad,
      ".",
    ));
    return Ok(unevaluated("ImageCompose", args));
  }

  let (
    Expr::Image {
      color_space: cs1,
      display_size: _,
      width: w1,
      height: h1,
      channels: ch1,
      data: data1,
      image_type: _,
    },
    Expr::Image {
      width: w2,
      height: h2,
      channels: ch2,
      data: data2,
      color_space: cs2,
      ..
    },
  ) = (base, overlay_expr)
  else {
    return Ok(unevaluated("ImageCompose", args));
  };

  let bw = *w1 as i64;
  let bh = *h1 as i64;
  let ow = *w2 as i64;
  let oh = *h2 as i64;
  let bch = *ch1 as usize;
  let och = *ch2 as usize;

  // wolframscript centers the overlay; the data buffer is laid out
  // top-down, but Wolfram positions things in image (bottom-up) y. Use
  // `floor(bw/2) - floor(ow/2)` for x and `ceil(bh/2) - ceil(oh/2)` for
  // the top-down y so behavior matches across even/odd sizes.
  let (mut offset_x, mut offset_y) =
    (bw / 2 - ow / 2, (bh + 1) / 2 - (oh + 1) / 2);
  // ImageCompose[image, overlay, pos, opos] puts the overlay's `opos` point
  // (default: its center) on the image's `pos` point (default: its center).
  if args.len() >= 3 {
    let base_pos = image_compose_position(&args[2], bw as f64, bh as f64);
    let over_pos = match args.get(3) {
      Some(spec) => image_compose_position(spec, ow as f64, oh as f64),
      None => Some((ow as f64 / 2.0, oh as f64 / 2.0)),
    };
    let (Some((px, py)), Some((qx, qy))) = (base_pos, over_pos) else {
      return Ok(unevaluated("ImageCompose", args));
    };
    // Image y grows upward; the buffer's rows run top-down.
    offset_x = (px - qx).round() as i64;
    offset_y = (bh as f64 - (py - qy) - oh as f64).round() as i64;
  }

  // Porter–Duff compositing on the color channels: with image and overlay
  // opacities αi, αo, the result has opacity a αo (1 - αi) + b αi (1 - αo)
  // + c αi αo, and the colors weighted the same way (the overlap showing
  // the overlay). A {image, α} overlay is faded by α. An image without an
  // alpha channel keeps none; its pixels are the premultiplied result.
  let base_alpha = has_alpha_channel(*ch1, *cs1);
  let over_alpha = has_alpha_channel(*ch2, *cs2);
  let bcolors = if base_alpha { bch - 1 } else { bch };
  let ocolors = if over_alpha { och - 1 } else { och };
  // An overlay with an alpha channel gives the result one too.
  let out_alpha = base_alpha || over_alpha;
  let out_ch = bcolors + usize::from(out_alpha);
  let (wa, wb, wc) = operator;
  let fade = alpha.unwrap_or(1.0);
  // Pixel values are single-precision; the arithmetic is done on them in
  // double precision and the result rounded back, as wolframscript does.
  let px = |v: f64| v as f32 as f64;
  let n = (bw * bh) as usize;
  let mut out: Vec<f64> = Vec::with_capacity(n * out_ch);
  for by in 0..bh {
    for bx in 0..bw {
      let base_idx = (by as usize * *w1 as usize + bx as usize) * bch;
      let (ox, oy) = (bx - offset_x, by - offset_y);
      let over_idx = ((0..ow).contains(&ox) && (0..oh).contains(&oy))
        .then(|| (oy as usize * *w2 as usize + ox as usize) * och);
      let ai = if base_alpha {
        px(data1[base_idx + bch - 1])
      } else {
        1.0
      };
      let ao = match over_idx {
        Some(i) => {
          (if over_alpha {
            px(data2[i + och - 1])
          } else {
            1.0
          }) * fade
        }
        None => 0.0,
      };
      let ar = wa * ao * (1.0 - ai) + wb * ai * (1.0 - ao) + wc * ai * ao;
      for c in 0..bcolors {
        let ci = px(data1[base_idx + c]);
        let co = match over_idx {
          Some(i) => px(data2[i + c.min(ocolors - 1)]),
          None => 0.0,
        };
        let premult = wa * co * ao * (1.0 - ai)
          + wb * ci * ai * (1.0 - ao)
          + wc * co * ai * ao;
        let value = if out_alpha {
          if ar > 0.0 { premult / ar } else { 0.0 }
        } else {
          premult
        };
        out.push(px(value));
      }
      if out_alpha {
        out.push(px(ar));
      }
    }
  }

  Ok(Expr::Image {
    color_space: if out_alpha {
      cs1.or(*cs2).or(match bcolors {
        1 => Some("Grayscale"),
        3 => Some("RGB"),
        _ => None,
      })
    } else {
      *cs1
    },
    display_size: None,
    width: *w1,
    height: *h1,
    channels: out_ch as u8,
    data: Arc::new(out),
    image_type: ImageType::Real32,
  })
}

/// Helper for pointwise image operations
fn pointwise_image_op(
  args: &[Expr],
  name: &str,
  op: fn(f64, f64) -> f64,
  op32: fn(f32, f32) -> f32,
) -> Result<Expr, InterpreterError> {
  if args.len() != 2 {
    return Err(InterpreterError::EvaluationError(format!(
      "{name} expects exactly 2 arguments"
    )));
  }

  // Real32 images store f32-quantized values in an f64 buffer; perform the
  // op in f32 so results match wolframscript's f32 image arithmetic.
  let apply = |a: f64, b: f64, is_real32: bool| -> f64 {
    if is_real32 {
      op32(a as f32, b as f32) as f64
    } else {
      op(a, b)
    }
  };

  // (Image, Image) — pointwise on matching dimensions.
  if let (
    Expr::Image {
      color_space: _,
      display_size: _,
      width: w1,
      height: h1,
      channels: ch1,
      data: data1,
      image_type: t1,
    },
    Expr::Image {
      width: w2,
      height: h2,
      channels: ch2,
      data: data2,
      ..
    },
  ) = (&args[0], &args[1])
  {
    // An image carrying an alpha channel combines with its opaque
    // counterpart (an RGBA rasterized graphic with an RGB photo, say) on
    // the shared color channels; a grayscale image broadcasts over a
    // color one.
    let alpha_pair = matches!((*ch1, *ch2), (2, 1) | (1, 2) | (4, 3) | (3, 4));
    let gray_pair = (*ch1 == 1) != (*ch2 == 1) && !alpha_pair;
    if ch1 != ch2 && !alpha_pair && !gray_pair {
      return Err(InterpreterError::EvaluationError(format!(
        "{name}: images must have the same number of channels"
      )));
    }
    let out_ch = if gray_pair {
      *ch1.max(ch2) as usize
    } else {
      *ch1.min(ch2) as usize
    };
    let (c1, c2) = (*ch1 as usize, *ch2 as usize);
    let (w1, h1, w2, h2) = (*w1 as i64, *h1 as i64, *w2 as i64, *h2 as i64);
    let is_r32 = matches!(t1, ImageType::Real32);
    // Images of different sizes: the result keeps the first image's size,
    // the second is centered over it, and pixels it does not cover keep
    // the first image's values.
    let (dx, dy) = ((w1 - w2).div_euclid(2), (h1 - h2).div_euclid(2));
    let mut new_data: Vec<f64> =
      Vec::with_capacity((w1 * h1) as usize * out_ch);
    for y in 0..h1 {
      let y2 = y - dy;
      for x in 0..w1 {
        let x2 = x - dx;
        let i1 = (y * w1 + x) as usize * c1;
        let covered = (0..h2).contains(&y2) && (0..w2).contains(&x2);
        let i2 = if covered {
          Some((y2 * w2 + x2) as usize * c2)
        } else {
          None
        };
        for k in 0..out_ch {
          let a = data1[i1 + if c1 == 1 { 0 } else { k }];
          new_data.push(match i2 {
            Some(i2) => {
              apply(a, data2[i2 + if c2 == 1 { 0 } else { k }], is_r32)
            }
            None => a,
          });
        }
      }
    }
    // Integer-typed images saturate at their range limits.
    let new_data =
      if matches!(t1, ImageType::Bit | ImageType::Byte | ImageType::Bit16) {
        new_data.into_iter().map(|v| v.clamp(0.0, 1.0)).collect()
      } else {
        new_data
      };
    return Ok(Expr::Image {
      color_space: None,
      display_size: None,
      width: w1 as u32,
      height: h1 as u32,
      channels: out_ch as u8,
      data: Arc::new(new_data),
      image_type: *t1,
    });
  }

  // (Image, {c1, c2, ...}) / ({c1, c2, ...}, Image) — one constant per
  // channel, e.g. the per-channel gain of a white balance.
  for (img_idx, list_idx) in [(0usize, 1usize), (1, 0)] {
    if let Expr::Image {
      width,
      height,
      channels,
      data,
      image_type,
      ..
    } = &args[img_idx]
      && let Expr::List(items) = &args[list_idx]
      && items.len() == *channels as usize
      && *channels > 1
    {
      let mut per_channel = Vec::with_capacity(items.len());
      for item in items {
        match crate::functions::math_ast::try_eval_to_f64(item) {
          Some(v) => per_channel.push(v),
          None => break,
        }
      }
      if per_channel.len() == items.len() {
        let is_r32 = matches!(image_type, ImageType::Real32);
        let ch = *channels as usize;
        let new_data: Vec<f64> = data
          .iter()
          .enumerate()
          .map(|(i, &v)| {
            let s = per_channel[i % ch];
            if img_idx == 0 {
              apply(v, s, is_r32)
            } else {
              apply(s, v, is_r32)
            }
          })
          .collect();
        return Ok(Expr::Image {
          color_space: None,
          display_size: None,
          width: *width,
          height: *height,
          channels: *channels,
          data: Arc::new(new_data),
          image_type: *image_type,
        });
      }
    }
  }

  // (Image, scalar) — apply `op(pixel, scalar)` to every pixel.
  if let Expr::Image {
    color_space: _,
    display_size: _,
    width,
    height,
    channels,
    data,
    image_type,
  } = &args[0]
    && let Some(s) = crate::functions::math_ast::try_eval_to_f64(&args[1])
  {
    let is_r32 = matches!(image_type, ImageType::Real32);
    let new_data: Vec<f64> =
      data.iter().map(|&v| apply(v, s, is_r32)).collect();
    return Ok(Expr::Image {
      color_space: None,
      display_size: None,
      width: *width,
      height: *height,
      channels: *channels,
      data: Arc::new(new_data),
      image_type: *image_type,
    });
  }
  // (scalar, Image) — apply `op(scalar, pixel)`.
  if let Expr::Image {
    color_space: _,
    display_size: _,
    width,
    height,
    channels,
    data,
    image_type,
  } = &args[1]
    && let Some(s) = crate::functions::math_ast::try_eval_to_f64(&args[0])
  {
    let is_r32 = matches!(image_type, ImageType::Real32);
    let new_data: Vec<f64> =
      data.iter().map(|&v| apply(s, v, is_r32)).collect();
    return Ok(Expr::Image {
      color_space: None,
      display_size: None,
      width: *width,
      height: *height,
      channels: *channels,
      data: Arc::new(new_data),
      image_type: *image_type,
    });
  }

  // Neither argument is a usable image (and no scalar broadcast applies).
  // Match wolframscript: identify the first non-image argument, emit
  // <Name>::imginv, and return the call unevaluated.
  let bad = if matches!(&args[0], Expr::Image { .. }) {
    &args[1]
  } else {
    &args[0]
  };
  crate::emit_message(&crate::syntax::format_message_with_expr(
    &format!("{name}::imginv: Expecting an image or graphics instead of "),
    bad,
    ".",
  ));
  Ok(unevaluated(name, args))
}

/// ImageAdd[img, x1, x2, …] — pointwise addition, threading through
/// each additional argument (scalar or image).
pub fn image_add_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  fold_pointwise(args, "ImageAdd", |a, b| a + b, |a, b| a + b)
}

/// ImageSubtract[img, x1, x2, …] — pointwise subtraction (folded).
pub fn image_subtract_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  fold_pointwise(args, "ImageSubtract", |a, b| a - b, |a, b| a - b)
}

/// ImageMultiply[img, x1, x2, …] — pointwise multiplication (folded).
pub fn image_multiply_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  fold_pointwise(args, "ImageMultiply", |a, b| a * b, |a, b| a * b)
}

/// Fold a pointwise binary image op over a list of trailing arguments.
fn fold_pointwise(
  args: &[Expr],
  name: &str,
  op: fn(f64, f64) -> f64,
  op32: fn(f32, f32) -> f32,
) -> Result<Expr, InterpreterError> {
  if args.len() < 2 {
    return Err(InterpreterError::EvaluationError(format!(
      "{name} expects at least 2 arguments"
    )));
  }
  if let Some((dims, vals, opts)) = image3d_scalar_volume(&args[0]) {
    let mut acc = vals;
    let mut ok = true;
    for next in &args[1..] {
      if let Some(c) = crate::functions::math_ast::try_eval_to_f64(next) {
        for v in &mut acc {
          *v = op(*v, c);
        }
      } else if let Some((d2, v2, _)) = image3d_scalar_volume(next)
        && d2[1..] == dims[1..]
      {
        let plane = dims[1] * dims[2];
        for (i, v) in acc.iter_mut().enumerate() {
          let other = if i / plane < d2[0] { v2[i] } else { 0.0 };
          *v = op(*v, other);
        }
      } else {
        ok = false;
        break;
      }
    }
    if ok {
      return Ok(image3d_from_volume(dims, &acc, opts));
    }
  }
  let mut acc = args[0].clone();
  for next in &args[1..] {
    acc = pointwise_image_op(&[acc, next.clone()], name, op, op32)?;
    // A pair that does not combine stops the fold, leaving the call as
    // written rather than folding the failure into the next argument.
    if matches!(&acc, Expr::FunctionCall { name: head, .. } if head == name) {
      return Ok(crate::helpers::unevaluated(name, args));
    }
  }
  Ok(acc)
}

/// RandomImage[{w, h}] - Random pixel values using crate::with_rng
pub fn random_image_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() > 2 {
    return Err(InterpreterError::EvaluationError(
      "RandomImage expects 0 to 2 arguments".into(),
    ));
  }

  // RandomImage[dist, …]: pixel values drawn from a distribution.
  if let Some(dist @ Expr::FunctionCall { name, .. }) = args.first()
    && name.ends_with("Distribution")
  {
    let (w, h) = if args.len() == 2 {
      let Some(dimensions) = positive_image_dimensions("RandomImage", &args[1])
      else {
        return Ok(unevaluated("RandomImage", args));
      };
      dimensions
    } else {
      (150u32, 150u32)
    };
    let len = (w as usize) * (h as usize);
    // RandomVariate's own complaints are not this call's: it reports bddist.
    crate::push_quiet();
    let sample = crate::evaluator::evaluate_expr_to_expr(&Expr::FunctionCall {
      name: "RandomVariate".to_string(),
      args: vec![dist.clone(), Expr::Integer(len as i128)].into(),
    });
    crate::pop_quiet();
    let data: Option<Vec<f64>> = match &sample {
      Ok(Expr::List(values)) if values.len() == len => {
        values.iter().map(try_eval_to_f64).collect()
      }
      _ => None,
    };
    let Some(data) = data else {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "RandomImage::bddist: The specified random distribution ",
        dist,
        " should generate a real number or a list of real numbers.",
      ));
      return Ok(unevaluated("RandomImage", args));
    };
    return Ok(Expr::Image {
      color_space: None,
      display_size: None,
      width: w,
      height: h,
      channels: 1,
      data: Arc::new(data),
      image_type: ImageType::Real32,
    });
  }
  // RandomImage[] → 150x150, [0,1]
  // RandomImage[max] / RandomImage[{min, max}] → 150x150
  // RandomImage[…, {w, h}] → w×h
  let range = match args.first() {
    None => Some((0.0, 1.0)),
    Some(Expr::List(range)) if range.len() == 2 => {
      try_eval_to_f64(&range[0]).zip(try_eval_to_f64(&range[1]))
    }
    Some(other) => try_eval_to_f64(other).map(|max| (0.0, max)),
  };
  // A range that is not real is a distribution that cannot be sampled;
  // neither is one past the machine reals (`RandomImage[10.^400]`).
  let Some((min_val, max_val)) =
    range.filter(|(lo, hi)| lo.is_finite() && hi.is_finite())
  else {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "RandomImage::bddist: The specified random distribution ",
      &args[0],
      " should \
       generate a real number or a list of real numbers.",
    ));
    return Ok(unevaluated("RandomImage", args));
  };
  // An empty range has nothing to sample; Wolfram reports the equivalent
  // uniform distribution as unusable and leaves the call unevaluated.
  // Negated on purpose: NaN bounds are not a usable range either.
  #[allow(clippy::neg_cmp_op_on_partial_ord)]
  if !(min_val < max_val) {
    // Echo the bounds as written, so an integer 0 is not reported as 0.
    let bound = |i: usize, fallback: f64| -> Expr {
      match args.first() {
        Some(Expr::List(range)) if range.len() == 2 => range[i].clone(),
        Some(other) if i == 1 => other.clone(),
        _ => {
          if fallback.fract() == 0.0 {
            Expr::Integer(fallback as i128)
          } else {
            Expr::Real(fallback)
          }
        }
      }
    };
    let range = Expr::List(vec![bound(0, min_val), bound(1, max_val)].into());
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "RandomImage::bddist: The specified random distribution UniformDistribution[",
      &range,
      "] should generate a real number or a list of real numbers.",
    ));
    return Ok(unevaluated("RandomImage", args));
  }

  let (w, h) = if args.len() == 2 {
    let Some(dimensions) = positive_image_dimensions("RandomImage", &args[1])
    else {
      return Ok(unevaluated("RandomImage", args));
    };
    dimensions
  } else {
    (150u32, 150u32)
  };

  use rand::RngExt;
  let channels = 1u8; // Grayscale by default (matches Wolfram)
  let len = (w as usize) * (h as usize) * (channels as usize);
  // Interpolated rather than offset by `max - min`, which overflows for a
  // range like {-1.*^308, 1.*^308}.
  let data: Vec<f64> = crate::with_rng(|rng| {
    (0..len)
      .map(|_| {
        let u: f64 = rng.random_range(0.0..1.0);
        (1.0 - u) * min_val + u * max_val
      })
      .collect()
  });

  Ok(Expr::Image {
    color_space: None,
    display_size: None,
    width: w,
    height: h,
    channels,
    data: Arc::new(data),
    image_type: ImageType::Real32,
  })
}

/// ImageTake[img, n] - take first n rows
/// ImageTake[img, {r1, r2}] - take rows r1..r2 (1-indexed inclusive)
/// ImageTake[img, {r1, r2}, {c1, c2}] - take rows r1..r2 and columns c1..c2
/// BinaryImageQ[img] — predicate: True iff the argument is a binary
/// (Bit-type) image. Non-images return False (no warning), matching
/// wolframscript's quiet predicate behavior.
pub fn binary_image_q_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let result = matches!(
    &args[0],
    Expr::Image {
      image_type: ImageType::Bit,
      ..
    }
  );
  Ok(bool_expr(result))
}

/// PixelValue[img, {x, y}] — pixel value at column x (1-indexed from the
/// left) and row y (1-indexed from the bottom). Out-of-bounds positions
/// return 0 (or a list of zeros for multi-channel images).
pub fn pixel_value_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let Expr::Image {
    color_space: _,
    display_size: _,
    width,
    height,
    channels,
    data,
    image_type,
  } = &args[0]
  else {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "PixelValue::imginv: Expecting an image or graphics instead of ",
      &args[0],
      ".",
    ));
    return Ok(unevaluated("PixelValue", args));
  };
  let Expr::List(pos) = &args[1] else {
    return Ok(unevaluated("PixelValue", args));
  };
  let coord = |e: &Expr| -> Option<i64> {
    match e {
      Expr::Integer(n) => Some(*n as i64),
      Expr::Real(f) => Some(f.round() as i64),
      _ => None,
    }
  };
  let ch = *channels as usize;
  let is_real32 = matches!(image_type, ImageType::Real32);
  let to_value = |v: f64| -> Expr {
    if is_real32 {
      Expr::Real((v as f32) as f64)
    } else {
      Expr::Real(v)
    }
  };
  let make_zero = || -> Expr {
    if ch == 1 {
      Expr::Real(0.0)
    } else {
      Expr::List(
        std::iter::repeat_n(Expr::Real(0.0), ch)
          .collect::<Vec<_>>()
          .into(),
      )
    }
  };

  if pos.len() != 2 {
    return Ok(make_zero());
  }
  let (Some(x), Some(y)) = (coord(&pos[0]), coord(&pos[1])) else {
    return Ok(unevaluated("PixelValue", args));
  };
  if x < 1 || y < 1 || x > *width as i64 || y > *height as i64 {
    return Ok(make_zero());
  }
  let row = (*height as i64 - y) as usize;
  let col = (x - 1) as usize;
  let base = row * (*width as usize) * ch + col * ch;

  if ch == 1 {
    Ok(to_value(data[base]))
  } else {
    let pixel: Vec<Expr> = (0..ch).map(|c| to_value(data[base + c])).collect();
    Ok(Expr::List(pixel.into()))
  }
}

/// TextRecognize[img, level?] — OCR stub. Real text recognition is not
/// implemented; this matches wolframscript's empty-output fallback when
/// no text is found in the image. For non-image input it emits the
/// TextRecognize::imgvinv warning and stays unevaluated.
pub fn text_recognize_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if !matches!(&args[0], Expr::Image { .. }) && !is_valid_image3d(&args[0]) {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "TextRecognize::imgvinv: Expecting an image, graphics or video instead of ",
      &args[0],
      ".",
    ));
    return Ok(unevaluated("TextRecognize", args));
  }
  // Two-arg form with a structural level: `Line`, `Word`, `Character`,
  // `Block` — wolframscript returns an empty list when no text is
  // found. Anything else falls back to the empty-string scalar.
  if args.len() >= 2
    && let Expr::String(s) = &args[1]
    && matches!(s.as_str(), "Line" | "Word" | "Character" | "Block")
  {
    return Ok(Expr::List(Vec::new().into()));
  }
  Ok(Expr::String(String::new()))
}

/// MedianFilter[arg, r] — stub. Emits MedianFilter::arg1 when first
/// arg isn't an image or list. (MaxFilter and MinFilter have their own
/// arg1 warnings inside their existing list-processing dispatch in
/// math_functions.rs.)
/// GradientFilter[list, r] — magnitude of the gradient of a 1-D list.
///
/// For radius `r = 1` this returns `|central difference|` (edge-replicated
/// at the boundaries), matching wolframscript's `GradientFilter[list, 1]`
/// output for purely numeric input. Larger radii or non-list inputs stay
/// symbolic.
pub fn gradient_filter_ast(
  all_args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let unevaluated = || unevaluated("GradientFilter", all_args);
  let option_start = all_args
    .iter()
    .position(|a| matches!(a, Expr::Rule { .. } | Expr::RuleDelayed { .. }))
    .unwrap_or(all_args.len());
  let (args, opts) = all_args.split_at(option_start);
  if args.len() != 2 {
    return Ok(unevaluated());
  }
  let Some(method) = gradient_method(opts) else {
    return Ok(unevaluated());
  };

  // 1D list input with radius 1: use the original central-difference
  // path (matches wolframscript's GradientFilter[{...}, 1] output).
  if let (Expr::List(elems), Some(r)) = (
    &args[0],
    crate::functions::math_ast::try_eval_to_f64(&args[1])
      .filter(|v| *v >= 0.0)
      .map(|v| v as usize),
  ) && r == 1
    && method == GradientMethod::Gaussian
    // Restrict to flat numeric lists (not nested-list matrices, which
    // need the 2D path further down).
    && !elems.iter().any(|e| matches!(e, Expr::List(_)))
  {
    let n = elems.len();
    let mut values: Vec<f64> = Vec::with_capacity(n);
    for e in elems {
      let Some(v) = crate::functions::math_ast::try_eval_to_f64(e) else {
        return Ok(unevaluated());
      };
      values.push(v);
    }
    if n == 0 {
      return Ok(Expr::List(Vec::new().into()));
    }
    if n == 1 {
      return Ok(Expr::List(vec![Expr::Real(0.0)].into()));
    }
    let mut out: Vec<Expr> = Vec::with_capacity(n);
    for i in 0..n {
      let left = if i == 0 { values[0] } else { values[i - 1] };
      let right = if i + 1 >= n {
        values[n - 1]
      } else {
        values[i + 1]
      };
      let g = (right - left) / 2.0;
      out.push(Expr::Real(g.abs()));
    }
    return Ok(Expr::List(out.into()));
  }

  // Image input (and any other radius spec): use the Bessel-based
  // discrete-Gaussian gradient. Parse radius / sigma.
  // The range `r` reaches `Round[r]` pixels (halves upward), with a scale
  // of `r/2` unless one is given.
  let (range, sigma) = match &args[1] {
    Expr::Integer(n) if *n >= 1 => (*n as f64, (*n as f64) / 2.0),
    Expr::Real(f) if *f > 0.0 && f.is_finite() => (*f, *f / 2.0),
    Expr::List(items) if items.len() == 2 => {
      let range = match &items[0] {
        Expr::Integer(n) if *n >= 1 => *n as f64,
        Expr::Real(f) if *f > 0.0 && f.is_finite() => *f,
        _ => return Ok(unevaluated()),
      };
      let sigma = match &items[1] {
        Expr::Integer(n) if *n > 0 => *n as f64,
        Expr::Real(f) if *f > 0.0 => *f,
        _ => return Ok(unevaluated()),
      };
      (range, sigma)
    }
    _ => return Ok(unevaluated()),
  };

  // Image input: separable 2D gradient.
  //   1. Build the 1D smooth kernel `T_k = exp(-σ²)·I_k(σ²)`
  //      (normalized, length 2·radius+1).
  //   2. Build the 1D derivative kernel `D[k] = -k·T[k] / Σ_j j²·T[j]`
  //      — chosen so applying D to a unit ramp recovers its slope.
  //   3. For each pixel compute
  //        ∂I/∂x = T ⊛_y D ⊛_x I,
  //        ∂I/∂y = D ⊛_y T ⊛_x I,
  //      then `|∇I| = √((∂I/∂x)² + (∂I/∂y)²)`.
  if let Expr::Image {
    color_space: _,
    display_size: _,
    width,
    height,
    channels,
    data,
    image_type,
  } = &args[0]
  {
    let w = *width as usize;
    let h = *height as usize;
    let ch = *channels as usize;
    if w == 0 || h == 0 {
      return Ok(args[0].clone());
    }
    let mut out: Vec<f64> = vec![0.0; data.len()];
    for c_idx in 0..ch {
      let plane: Vec<f64> = (0..w * h).map(|i| data[i * ch + c_idx]).collect();
      let kernels = GradientKernels::for_range(method, range, sigma);
      let (dx, dy) = plane_gradient(&plane, w, h, &kernels, &kernels);
      for i in 0..w * h {
        out[i * ch + c_idx] = dx[i].hypot(dy[i]);
      }
    }
    return Ok(Expr::Image {
      color_space: None,
      display_size: None,
      width: *width,
      height: *height,
      channels: *channels,
      data: Arc::new(out),
      image_type: *image_type,
    });
  }

  Ok(unevaluated())
}

/// The derivative a gradient is built from, as its `Method` option names it.
#[derive(Clone, Copy, PartialEq)]
enum GradientMethod {
  /// Derivative of the discrete Gaussian (the default, `"Canny"`).
  Gaussian,
  /// Binomial generalization of the Sobel kernels.
  Sobel,
  /// Derivative of a two-sided exponential.
  ShenCastan,
}

/// Read a gradient's `Method` option; `None` for anything that is not a
/// known method (the call is left unevaluated).
fn gradient_method(opts: &[Expr]) -> Option<GradientMethod> {
  let mut method = GradientMethod::Gaussian;
  for o in opts {
    let (Expr::Rule {
      pattern,
      replacement,
    }
    | Expr::RuleDelayed {
      pattern,
      replacement,
    }) = o
    else {
      return None;
    };
    if !matches!(pattern.as_ref(), Expr::Identifier(k) if k == "Method") {
      return None;
    }
    method = match replacement.as_ref() {
      Expr::String(m) if m == "Sobel" => GradientMethod::Sobel,
      Expr::String(m) if m == "ShenCastan" => GradientMethod::ShenCastan,
      Expr::String(m) if m == "Canny" || m == "Gaussian" => {
        GradientMethod::Gaussian
      }
      Expr::Identifier(a) if a == "Automatic" => GradientMethod::Gaussian,
      _ => return None,
    };
  }
  Some(method)
}

/// The two partial derivatives of one image plane, smoothed by the
/// discrete Gaussian of half-width `radius` and standard deviation
/// `sigma`: `dx = D ⊛_x (T ⊛_y plane)` and `dy = D ⊛_y (T ⊛_x plane)`,
/// where `T` is `gaussian_filter_kernel` and `D` its derivative. Shared
/// by `GradientFilter`, whose result is the magnitude, and by
/// `EdgeDetect`, which also needs the direction.
fn plane_gradient(
  plane: &[f64],
  w: usize,
  h: usize,
  vertical: &GradientKernels,
  horizontal: &GradientKernels,
) -> (Vec<f64>, Vec<f64>) {
  let (smooth_rows, derivative_rows) =
    (&horizontal.smooth, &horizontal.derivative);
  let (smooth_columns, derivative_columns) =
    (&vertical.smooth, &vertical.derivative);
  let along_rows = |source: &[f64], kernel: &[f64]| {
    let mut out = vec![0.0; w * h];
    for y in 0..h {
      let row: Vec<f64> = (0..w).map(|x| source[y * w + x]).collect();
      let filtered =
        crate::functions::math_ast::convolve_edge_padded(&row, kernel);
      out[y * w..y * w + w].copy_from_slice(&filtered);
    }
    out
  };
  let along_columns = |source: &[f64], kernel: &[f64]| {
    let mut out = vec![0.0; w * h];
    for x in 0..w {
      let column: Vec<f64> = (0..h).map(|y| source[y * w + x]).collect();
      let filtered =
        crate::functions::math_ast::convolve_edge_padded(&column, kernel);
      for y in 0..h {
        out[y * w + x] = filtered[y];
      }
    }
    out
  };
  (
    along_rows(&along_columns(plane, smooth_columns), derivative_rows),
    along_columns(&along_rows(plane, smooth_rows), derivative_columns),
  )
}

/// The smoothing and derivative kernels a gradient uses along one axis.
struct GradientKernels {
  smooth: Vec<f64>,
  derivative: Vec<f64>,
}

impl GradientKernels {
  /// The kernels of `method` for a range of `radius` pixels, with the scale
  /// `radius/2` where the method has one.
  fn for_radius(method: GradientMethod, radius: f64) -> Self {
    Self::for_range(method, radius, radius / 2.0)
  }

  /// The kernels of `method` reaching `Round[range]` pixels (a half rounds
  /// up, so a range below 1/2 leaves no gradient at all), with the scale
  /// `sigma` where the method has one.
  fn for_range(method: GradientMethod, range: f64, sigma: f64) -> Self {
    let half_width = kernel_half_width(range);
    if half_width == 0 {
      return GradientKernels {
        smooth: vec![1.0],
        derivative: vec![0.0],
      };
    }
    match method {
      GradientMethod::Sobel => Self::sobel(half_width),
      GradientMethod::ShenCastan => Self::shen_castan(half_width, range, sigma),
      GradientMethod::Gaussian => Self::gaussian(GaussianAxis {
        radius: half_width,
        sigma,
      }),
    }
  }

  /// `Method -> "ShenCastan"`: the two-sided exponential `q^Abs[k]` cut
  /// off at the half-width, and its derivative `-Sign[k] q^Abs[k]`, as
  /// `ShenCastanMatrix` gives them. The decay `q = Erfc[Sqrt[2]]^(1/(2
  /// sigma))` leaves, at twice the scale, the weight a Gaussian has beyond
  /// two standard deviations. The derivative is scaled so a unit ramp has
  /// slope 1. The exponential is divided by its sum up to the *range*,
  /// `(1 + q - 2 q^(range + 1))/(1 - q)`, which is the sum of the kernel
  /// (so it sums to 1) only when the range is a whole number.
  fn shen_castan(half_width: usize, range: f64, sigma: f64) -> Self {
    // Log[Erfc[Sqrt[2]]]
    const LOG_TAIL: f64 = -3.090037153122087;
    let radius = half_width as i64;
    let q = if sigma > 0.0 {
      (LOG_TAIL / (2.0 * sigma)).exp()
    } else {
      0.0
    };
    let weight = |k: i64| q.powi(k.unsigned_abs() as i32);
    let total = (1.0 + q - 2.0 * q.powf(range + 1.0)) / (1.0 - q);
    let smooth = (-radius..=radius).map(|k| weight(k) / total).collect();
    let slope: f64 =
      (-radius..=radius).map(|k| k.abs() as f64 * weight(k)).sum();
    let derivative = (-radius..=radius)
      .map(|k| {
        if slope > 0.0 {
          -(k.signum() as f64) * weight(k) / slope
        } else {
          0.0
        }
      })
      .collect();
    GradientKernels { smooth, derivative }
  }

  /// The discrete Gaussian and its derivative (`GradientFilter`'s default).
  fn gaussian(axis: GaussianAxis) -> Self {
    let smooth = gaussian_filter_kernel(axis.radius, axis.sigma);
    let derivative = gradient_filter_derivative_kernel(&smooth);
    GradientKernels { smooth, derivative }
  }

  /// `Method -> "Sobel"` of half-width `r`: the binomial smoothing kernel
  /// `Binomial[2r, k]/2^(2r)` and the difference of the order `2r-1`
  /// binomial (`{1, 0, -1}/2` for `r = 1`, `{1, 2, 0, -2, -1}/8` for
  /// `r = 2`), so a unit ramp has slope 1.
  fn sobel(radius: usize) -> Self {
    let radius = radius.max(1);
    let binomial = |n: usize| -> Vec<f64> {
      let mut row = vec![1.0_f64];
      for _ in 0..n {
        let mut next = vec![0.0; row.len() + 1];
        for (i, v) in row.iter().enumerate() {
          next[i] += v / 2.0;
          next[i + 1] += v / 2.0;
        }
        row = next;
      }
      row
    };
    let smooth = binomial(2 * radius);
    let b = binomial(2 * radius - 1);
    let derivative = (0..=2 * radius)
      .map(|i| {
        b.get(i).copied().unwrap_or(0.0) - if i == 0 { 0.0 } else { b[i - 1] }
      })
      .collect();
    GradientKernels { smooth, derivative }
  }
}

/// The half-width of the kernel a filter range of `range` pixels names:
/// `Round[range]`, a half rounding up.
fn kernel_half_width(range: f64) -> usize {
  if range.is_finite() && range > 0.0 {
    (range + 0.5).floor() as usize
  } else {
    0
  }
}

/// 1D Gaussian derivative kernel `D[k] = -k·T[k] / Σ_j j²·T[j]`. The
/// denominator normalizes the kernel so that applying it to a unit
/// ramp (`{0, 1, 2, …}`) recovers slope 1 — wolframscript uses the
/// same normalization.
fn gradient_filter_derivative_kernel(smooth: &[f64]) -> Vec<f64> {
  let len = smooth.len();
  let radius = (len.saturating_sub(1) / 2) as i64;
  let mut d: Vec<f64> = Vec::with_capacity(len);
  let mut denom: f64 = 0.0;
  for (i, &t_val) in smooth.iter().enumerate() {
    let k = i as i64 - radius;
    let kf = k as f64;
    d.push(-kf * t_val);
    denom += kf * kf * t_val;
  }
  if denom > 0.0 {
    for v in &mut d {
      *v /= denom;
    }
  }
  d
}

/// LaplacianFilter[image, r] — sum of the second derivatives of the
/// image smoothed by the discrete Gaussian of half-width `r` and
/// standard deviation `r/2`: `L ⊛_x (T ⊛_y I) + L ⊛_y (T ⊛_x I)`, where
/// `T` is `gaussian_filter_kernel` and `L[k] = T[k-1] - 2·T[k] + T[k+1]`
/// (so a unit parabola `k²` yields 2). Padding repeats the edge pixel.
pub fn laplacian_filter_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unevaluated = || unevaluated("LaplacianFilter", args);
  let Expr::Image {
    width,
    height,
    channels,
    data,
    image_type,
    ..
  } = &args[0]
  else {
    return Ok(unevaluated());
  };
  let axis = match expr_to_f64_opt(&args[1]) {
    // The range is a whole number of pixels.
    Some(r) if r > 0.0 && r.fract() != 0.0 => {
      crate::emit_message(&crate::syntax::format_message_pieces(&[
        crate::syntax::MessagePiece::Text(
          "LaplacianFilter::bdrad: ".to_string(),
        ),
        crate::syntax::MessagePiece::Expr(&args[1]),
        crate::syntax::MessagePiece::Text(
          " is not a valid neighborhood range specification.".to_string(),
        ),
      ]));
      return Ok(unevaluated());
    }
    Some(r) if r >= 1.0 => gaussian_axis_from_radius(r),
    _ => return Ok(unevaluated()),
  };
  let w = *width as usize;
  let h = *height as usize;
  let ch = *channels as usize;
  if w == 0 || h == 0 {
    return Ok(args[0].clone());
  }
  let smooth = gaussian_filter_kernel(axis.radius, axis.sigma);
  let wide = gaussian_filter_kernel(axis.radius + 1, axis.sigma);
  let mut second: Vec<f64> = (1..wide.len() - 1)
    .map(|i| wide[i - 1] - 2.0 * wide[i] + wide[i + 1])
    .collect();
  // Truncating the kernel must not leak a constant response, so the
  // center tap absorbs the truncation error and the taps sum to zero.
  let center = axis.radius;
  let others: f64 = second
    .iter()
    .enumerate()
    .filter(|(i, _)| *i != center)
    .map(|(_, v)| v)
    .sum();
  second[center] = -others;
  let convolve = crate::functions::math_ast::convolve_edge_padded;
  let along_rows = |source: &[f64], kernel: &[f64]| {
    let mut out = vec![0.0; w * h];
    for y in 0..h {
      let filtered = convolve(&source[y * w..(y + 1) * w], kernel);
      out[y * w..(y + 1) * w].copy_from_slice(&filtered);
    }
    out
  };
  let along_columns = |source: &[f64], kernel: &[f64]| {
    let mut out = vec![0.0; w * h];
    for x in 0..w {
      let column: Vec<f64> = (0..h).map(|y| source[y * w + x]).collect();
      let filtered = convolve(&column, kernel);
      for y in 0..h {
        out[y * w + x] = filtered[y];
      }
    }
    out
  };
  let mut out: Vec<f64> = vec![0.0; data.len()];
  for c_idx in 0..ch {
    let plane: Vec<f64> = (0..w * h).map(|i| data[i * ch + c_idx]).collect();
    let dxx = along_rows(&along_columns(&plane, &smooth), &second);
    let dyy = along_columns(&along_rows(&plane, &smooth), &second);
    for i in 0..w * h {
      out[i * ch + c_idx] = dxx[i] + dyy[i];
    }
  }
  Ok(Expr::Image {
    color_space: None,
    display_size: None,
    width: *width,
    height: *height,
    channels: *channels,
    data: Arc::new(out),
    image_type: *image_type,
  })
}

pub fn median_filter_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  // A list argument reads its range like the other neighborhood filters:
  // the magnitude, and a whole number or nothing. An image keeps taking
  // any non-negative radius it is handed.
  if matches!(&args[0], Expr::List(_)) {
    let Some(radius) = neighborhood_radius(
      "MedianFilter",
      &args[1],
      NeighborhoodRange::Whole,
      true,
    ) else {
      return Ok(unevaluated("MedianFilter", args));
    };
    let mut whole = args.to_vec();
    whole[1] = Expr::Integer(radius as i128);
    return Ok(median_filter_body(&whole));
  }
  Ok(median_filter_body(args))
}

/// The body of `median_filter_ast`, reached with a range already
/// resolved for list data.
fn median_filter_body(args: &[Expr]) -> Expr {
  let r = crate::functions::math_ast::try_eval_to_f64(&args[1])
    .filter(|v| *v >= 0.0)
    .map(clamp_radius);

  // MedianFilter[Image, r] — apply 2D median filter per channel on the
  // pixel buffer; result preserves precision and image type.
  if let (
    Expr::Image {
      color_space: _,
      display_size: _,
      width,
      height,
      channels,
      data,
      image_type,
    },
    Some(r),
  ) = (&args[0], r)
  {
    let w = *width as usize;
    let h = *height as usize;
    let ch = *channels as usize;
    let mut new_data = vec![0.0; data.len()];
    for c_idx in 0..ch {
      let side = (2 * r + 1).min(w.max(h));
      let mut window: Vec<f64> = Vec::with_capacity(side * side);
      for y in 0..h {
        for x in 0..w {
          window.clear();
          let y0 = y.saturating_sub(r);
          let y1 = (y + r).min(h - 1);
          let x0 = x.saturating_sub(r);
          let x1 = (x + r).min(w - 1);
          for yy in y0..=y1 {
            for xx in x0..=x1 {
              window.push(data[(yy * w + xx) * ch + c_idx]);
            }
          }
          window.sort_by(|a, b| {
            a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal)
          });
          // wolframscript uses the upper median (no averaging) for images
          // so the result stays in the original value set — important for
          // Byte / Bit images where averaging would invent new values.
          let n = window.len();
          let med = window[n / 2];
          new_data[(y * w + x) * ch + c_idx] = med;
        }
      }
    }
    return Expr::Image {
      color_space: None,
      display_size: None,
      width: *width,
      height: *height,
      channels: *channels,
      data: Arc::new(new_data),
      image_type: *image_type,
    };
  }

  // MedianFilter[list, r] — flat 1D or 2D nested-list median filter
  // (window clipped at boundaries).
  if let (Expr::List(elems), Some(r)) = (&args[0], r) {
    // 2D path: every element is a List of the same length.
    if !elems.is_empty()
      && elems.iter().all(|row| {
        matches!(row, Expr::List(items) if items.len() == match &elems[0] {
          Expr::List(first) => first.len(),
          _ => 0,
        })
      })
    {
      let h = elems.len();
      let w = match &elems[0] {
        Expr::List(items) => items.len(),
        _ => 0,
      };
      let get = |y: usize, x: usize| -> Expr {
        match &elems[y] {
          Expr::List(row) => row[x].clone(),
          _ => unreachable!(),
        }
      };
      let mut rows: Vec<Expr> = Vec::with_capacity(h);
      for y in 0..h {
        let mut new_row: Vec<Expr> = Vec::with_capacity(w);
        for x in 0..w {
          let y0 = y.saturating_sub(r);
          let y1 = (y + r).min(h - 1);
          let x0 = x.saturating_sub(r);
          let x1 = (x + r).min(w - 1);
          let mut window: Vec<Expr> =
            Vec::with_capacity((y1 - y0 + 1) * (x1 - x0 + 1));
          for yy in y0..=y1 {
            for xx in x0..=x1 {
              window.push(get(yy, xx));
            }
          }
          let med = crate::evaluator::evaluate_expr_to_expr(&call(
            "Median",
            vec![Expr::List(window.into())],
          ))
          .unwrap_or_else(|_| get(y, x));
          new_row.push(med);
        }
        rows.push(Expr::List(new_row.into()));
      }
      return Expr::List(rows.into());
    }
    // 1D path.
    let n = elems.len();
    let mut result = Vec::with_capacity(n);
    for i in 0..n {
      let lo = i.saturating_sub(r);
      let hi = if i + r < n { i + r } else { n - 1 };
      let window: Vec<Expr> = elems[lo..=hi].to_vec();
      let med = crate::evaluator::evaluate_expr_to_expr(&call(
        "Median",
        vec![Expr::List(window.into())],
      ))
      .unwrap_or_else(|_| elems[i].clone());
      result.push(med);
    }
    return Expr::List(result.into());
  }

  let valid = matches!(&args[0], Expr::Image { .. } | Expr::List(_));
  if !valid {
    // wolframscript prints MedianFilter::arg1 to stdout for a non-array arg.
    crate::emit_message_to_stdout(&crate::syntax::format_message_with_expr(
      "MedianFilter::arg1: The first argument ",
      &args[0],
      " should be a rectangular array, image or video.",
    ));
  }
  unevaluated("MedianFilter", args)
}

/// MeanFilter[arg, r] — replace every element by the mean of the values
/// in a neighborhood of radius `r` (window clipped at boundaries).
/// Supports flat 1D lists and rectangular 2D nested lists. A negative
/// integer radius is treated as its absolute value (matching
/// wolframscript). Non-integer radii emit MeanFilter::bdrad and the
/// expression is returned unevaluated.
pub fn mean_filter_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  // MeanFilter[Image, r] — the mean of each clipped neighborhood, per
  // channel, on the pixel buffer. Samples land back in the image's own
  // precision, which for the usual Real32 image is what rounds 4/9 to
  // 0.4444444477558136 the way wolframscript reports it.
  if let (
    Expr::Image {
      color_space,
      display_size: _,
      width,
      height,
      channels,
      data,
      image_type,
    },
    Some(r),
  ) = (
    &args[0],
    crate::functions::math_ast::try_eval_to_f64(&args[1])
      .filter(|v| v.fract() == 0.0)
      .map(|v| v.abs() as usize),
  ) {
    let (w, h, ch) = (*width as usize, *height as usize, *channels as usize);
    let mut new_data = vec![0.0; data.len()];
    for c_idx in 0..ch {
      for y in 0..h {
        for x in 0..w {
          let y0 = y.saturating_sub(r);
          let y1 = (y + r).min(h.saturating_sub(1));
          let x0 = x.saturating_sub(r);
          let x1 = (x + r).min(w.saturating_sub(1));
          let mut sum = 0.0;
          let mut count = 0.0;
          for yy in y0..=y1 {
            for xx in x0..=x1 {
              sum += data[(yy * w + xx) * ch + c_idx];
              count += 1.0;
            }
          }
          new_data[(y * w + x) * ch + c_idx] = sum / count;
        }
      }
    }
    return Ok(quantize_image(Expr::Image {
      color_space: *color_space,
      display_size: None,
      width: *width,
      height: *height,
      channels: *channels,
      data: Arc::new(new_data),
      image_type: *image_type,
    }));
  }
  Ok(aggregating_filter_ast(
    args,
    "Mean",
    "MeanFilter",
    NeighborhoodRange::Whole,
  ))
}

/// The same image with every sample stored at its own precision, so a
/// `Real32` image reports the values it can actually hold.
fn quantize_image(image: Expr) -> Expr {
  let Expr::Image {
    color_space,
    display_size: _,
    width,
    height,
    channels,
    data,
    image_type,
  } = &image
  else {
    return image;
  };
  let rounded: Vec<f64> = match image_type {
    ImageType::Real32 => data.iter().map(|v| *v as f32 as f64).collect(),
    _ => data.to_vec(),
  };
  Expr::Image {
    color_space: *color_space,
    display_size: None,
    width: *width,
    height: *height,
    channels: *channels,
    data: Arc::new(rounded),
    image_type: *image_type,
  }
}

/// `ImageFilter[f, image, r]` — `f` applied to the range-`r` neighborhood of
/// every pixel, in each channel. Unlike the aggregating filters, the window is
/// always the full `(2r+1)` square: the image is extended by repeating its
/// edge samples rather than clipped, so a corner sees as many values as the
/// center does.
///
/// With `Interleaving -> True` the channels are not filtered one at a time:
/// `f` sees the window as a matrix of whole pixels (each the list of its
/// channel values) and answers the new pixel's list of channel values.
pub fn image_filter_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let echo = || Ok(unevaluated("ImageFilter", args));
  if args.len() < 3 {
    return echo();
  }
  let mut interleaving = false;
  for opt in &args[3..] {
    match opt {
      Expr::Rule {
        pattern,
        replacement,
      }
      | Expr::RuleDelayed {
        pattern,
        replacement,
      } if matches!(pattern.as_ref(), Expr::Identifier(n) if n == "Interleaving") =>
      {
        interleaving =
          matches!(replacement.as_ref(), Expr::Identifier(v) if v == "True");
      }
      _ => return echo(),
    }
  }
  let Expr::Image {
    color_space,
    display_size: _,
    width,
    height,
    channels,
    data,
    image_type,
  } = &args[1]
  else {
    return echo();
  };
  let Some(r) = crate::functions::math_ast::try_eval_to_f64(&args[2])
    .filter(|v| v.fract() == 0.0 && *v >= 0.0)
    .map(|v| v as usize)
  else {
    return echo();
  };
  let (w, h, ch) = (*width as usize, *height as usize, *channels as usize);
  if w == 0 || h == 0 {
    return echo();
  }
  // Samples are reported at the image's own precision, so that is what the
  // filter sees.
  let held: Vec<f64> = match image_type {
    ImageType::Real32 => data.iter().map(|v| *v as f32 as f64).collect(),
    _ => data.to_vec(),
  };
  let span = 2 * r + 1;
  let mut new_data = vec![0.0; held.len()];
  // The sample at (x, y) after extending the image by its edges.
  let edge_index = |x: usize, y: usize, dx: usize, dy: usize| {
    let yy = (y + dy).saturating_sub(r).min(h - 1);
    let xx = (x + dx).saturating_sub(r).min(w - 1);
    (yy * w + xx) * ch
  };
  if interleaving && ch > 1 {
    for y in 0..h {
      for x in 0..w {
        let rows: Vec<Expr> = (0..span)
          .map(|dy| {
            let row: Vec<Expr> = (0..span)
              .map(|dx| {
                let base = edge_index(x, y, dx, dy);
                Expr::List(
                  held[base..base + ch]
                    .iter()
                    .map(|v| Expr::Real(*v))
                    .collect::<Vec<_>>()
                    .into(),
                )
              })
              .collect();
            Expr::List(row.into())
          })
          .collect();
        let applied = crate::evaluator::apply_function_to_arg(
          &args[0],
          &Expr::List(rows.into()),
        )?;
        // The filter answers one value per channel for the new pixel.
        let Expr::List(values) = &applied else {
          return echo();
        };
        if values.len() != ch {
          return echo();
        }
        for (c_idx, v) in values.iter().enumerate() {
          let Some(value) = crate::functions::math_ast::try_eval_to_f64(v)
          else {
            return echo();
          };
          new_data[(y * w + x) * ch + c_idx] = value;
        }
      }
    }
    return Ok(quantize_image(Expr::Image {
      color_space: *color_space,
      display_size: None,
      width: *width,
      height: *height,
      channels: *channels,
      data: Arc::new(new_data),
      image_type: *image_type,
    }));
  }
  for c_idx in 0..ch {
    for y in 0..h {
      for x in 0..w {
        let mut rows = Vec::with_capacity(span);
        for dy in 0..span {
          // An index past an edge takes the edge sample.
          let mut row = Vec::with_capacity(span);
          for dx in 0..span {
            row.push(Expr::Real(held[edge_index(x, y, dx, dy) + c_idx]));
          }
          rows.push(Expr::List(row.into()));
        }
        let applied = crate::evaluator::apply_function_to_arg(
          &args[0],
          &Expr::List(rows.into()),
        )?;
        // A filter that does not answer one number per pixel is not one this
        // builds an image from.
        let Some(value) = crate::functions::math_ast::try_eval_to_f64(&applied)
        else {
          return echo();
        };
        new_data[(y * w + x) * ch + c_idx] = value;
      }
    }
  }
  Ok(quantize_image(Expr::Image {
    color_space: *color_space,
    display_size: None,
    width: *width,
    height: *height,
    channels: *channels,
    data: Arc::new(new_data),
    image_type: *image_type,
  }))
}

/// `ImageDifference[a, b]` — the absolute difference of two images of the
/// same size, sample by sample.
pub fn image_difference_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let echo = || Ok(unevaluated("ImageDifference", args));
  if args.len() != 2 {
    return echo();
  }
  // Samples are stored at full precision and only reported at the image's
  // own, so the difference has to be taken between the values the image
  // actually holds.
  let parts = |e: &Expr| match e {
    Expr::Image {
      width,
      height,
      channels,
      data,
      image_type,
      ..
    } => {
      let held: Vec<f64> = match image_type {
        ImageType::Real32 => data.iter().map(|v| *v as f32 as f64).collect(),
        _ => data.to_vec(),
      };
      Some((*width, *height, *channels, held))
    }
    _ => None,
  };
  for arg in args {
    if parts(arg).is_none() {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "ImageDifference::imginv: Expecting an image or graphics instead of ",
        arg,
        ".",
      ));
      return echo();
    }
  }
  let (w1, h1, c1, a) = parts(&args[0]).expect("checked above");
  let (w2, h2, c2, b) = parts(&args[1]).expect("checked above");
  if (w1, h1, c1) != (w2, h2, c2) {
    crate::emit_message(
      "ImageDifference::imginvd: Expecting images of the same size in the \
       input.",
    );
    return echo();
  }
  let data: Vec<f64> =
    a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).collect();
  // The difference of two images is reported at Real32 whatever they were
  // stored as.
  Ok(quantize_image(Expr::Image {
    color_space: None,
    display_size: None,
    width: w1,
    height: h1,
    channels: c1,
    data: Arc::new(data),
    image_type: ImageType::Real32,
  }))
}

/// StandardDeviationFilter[data, r] — like MeanFilter but each window is
/// summarized by its (sample) StandardDeviation. Results are exact when the
/// input is exact. A window of a single element has no sample standard
/// deviation, so a zero range — or data with only one element — reports
/// `StandardDeviationFilter::shlen` rather than letting `StandardDeviation`
/// complain about a length under its own name.
pub fn standard_deviation_filter_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  if let Expr::List(elems) = &args[0]
    && let Some(radius) = neighborhood_radius(
      "StandardDeviationFilter",
      &args[1],
      NeighborhoodRange::Whole,
      false,
    )
    && (radius == 0 || elems.len() < 2)
  {
    crate::emit_message(
      "StandardDeviationFilter::shlen: Cannot compute the standard \
       deviation of one element.",
    );
    return Ok(unevaluated("StandardDeviationFilter", args));
  }
  Ok(aggregating_filter_ast(
    args,
    "StandardDeviation",
    "StandardDeviationFilter",
    NeighborhoodRange::Whole,
  ))
}

/// `aggregating_filter_ast` for callers outside this module.
pub fn aggregating_filter_public(
  args: &[Expr],
  agg: &str,
  filter_name: &str,
  range: NeighborhoodRange,
) -> Result<Expr, InterpreterError> {
  Ok(aggregating_filter_ast(args, agg, filter_name, range))
}

/// How a neighborhood filter reads its range argument. All of them take
/// the magnitude, so a negative range filters the same neighborhood as
/// its positive counterpart, but they differ on fractions: `MinFilter`,
/// `MaxFilter` and `CommonestFilter` round any real up, while
/// `MeanFilter`, `MedianFilter` and `StandardDeviationFilter` insist on a
/// whole number and report anything else.
#[derive(Clone, Copy, PartialEq)]
pub enum NeighborhoodRange {
  /// `Abs[r]`, and `<head>::bdrad` if that is not an integer.
  Whole,
  /// `Ceiling[Abs[r]]` for any real.
  RoundedUp,
}

/// The radius named by a filter's range argument. `None` for a range
/// that names none; pass `report` to emit `<head>::bdrad` for it, which
/// the caller defers until it knows the first argument was data at all.
pub fn neighborhood_radius(
  head: &str,
  spec: &Expr,
  range: NeighborhoodRange,
  report: bool,
) -> Option<usize> {
  let reject = || {
    if report {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        &format!("{head}::bdrad: "),
        spec,
        " is not a valid neighborhood range specification.",
      ));
    }
    None
  };
  let Some(magnitude) =
    crate::functions::math_ast::try_eval_to_f64(spec).map(f64::abs)
  else {
    return reject();
  };
  match range {
    NeighborhoodRange::Whole if magnitude.fract() != 0.0 => reject(),
    NeighborhoodRange::Whole => Some(clamp_radius(magnitude)),
    NeighborhoodRange::RoundedUp => Some(clamp_radius(magnitude.ceil())),
  }
}

/// A neighborhood radius as a window offset. Windows are clipped to the
/// data, so every radius past any data size acts alike; capping it keeps
/// `index + radius` from overflowing for a radius like `10^30`.
pub(crate) fn clamp_radius(radius: f64) -> usize {
  const MAX_RADIUS: f64 = (1u64 << 32) as f64;
  radius.min(MAX_RADIUS) as usize
}

/// Shared engine for windowed aggregating filters (MeanFilter,
/// StandardDeviationFilter, …): slide a truncated radius-`r` window over a 1D
/// list or 2D array and replace each element with `agg` of its window.
fn aggregating_filter_ast(
  args: &[Expr],
  agg: &str,
  filter_name: &str,
  range: NeighborhoodRange,
) -> Expr {
  let r = neighborhood_radius(filter_name, &args[1], range, false);

  if let (Expr::List(elems), Some(r)) = (&args[0], r) {
    // 2D path: every element is a List of the same (non-zero) length.
    if !elems.is_empty()
      && elems.iter().all(|row| {
        matches!(row, Expr::List(items) if items.len() == match &elems[0] {
          Expr::List(first) => first.len(),
          _ => 0,
        })
      })
      && matches!(&elems[0], Expr::List(items) if !items.is_empty())
    {
      let h = elems.len();
      let w = match &elems[0] {
        Expr::List(items) => items.len(),
        _ => 0,
      };
      let get = |y: usize, x: usize| -> Expr {
        match &elems[y] {
          Expr::List(row) => row[x].clone(),
          _ => unreachable!(),
        }
      };
      let mut rows: Vec<Expr> = Vec::with_capacity(h);
      for y in 0..h {
        let mut new_row: Vec<Expr> = Vec::with_capacity(w);
        for x in 0..w {
          let y0 = y.saturating_sub(r);
          let y1 = (y + r).min(h - 1);
          let x0 = x.saturating_sub(r);
          let x1 = (x + r).min(w - 1);
          let mut window: Vec<Expr> =
            Vec::with_capacity((y1 - y0 + 1) * (x1 - x0 + 1));
          for yy in y0..=y1 {
            for xx in x0..=x1 {
              window.push(get(yy, xx));
            }
          }
          let mean = crate::evaluator::evaluate_expr_to_expr(&call(
            agg,
            vec![Expr::List(window.into())],
          ))
          .unwrap_or_else(|_| get(y, x));
          new_row.push(mean);
        }
        rows.push(Expr::List(new_row.into()));
      }
      return Expr::List(rows.into());
    }
    // 1D path.
    let n = elems.len();
    let mut result = Vec::with_capacity(n);
    for i in 0..n {
      let lo = i.saturating_sub(r);
      let hi = if i + r < n { i + r } else { n - 1 };
      let window: Vec<Expr> = elems[lo..=hi].to_vec();
      let mean = crate::evaluator::evaluate_expr_to_expr(&call(
        agg,
        vec![Expr::List(window.into())],
      ))
      .unwrap_or_else(|_| elems[i].clone());
      result.push(mean);
    }
    return Expr::List(result.into());
  }

  // A range that named no radius has already been reported.
  if r.is_none() && matches!(&args[0], Expr::List(_)) {
    neighborhood_radius(filter_name, &args[1], range, true);
  } else if !matches!(&args[0], Expr::Image { .. } | Expr::List(_)) {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      &format!("{filter_name}::arg1: The first argument "),
      &args[0],
      " should be a rectangular array, image or video.",
    ));
  }
  unevaluated(filter_name, args)
}

/// ImageCorrelate[img, kernel] — 2D correlation per channel: each output
/// pixel is the kernel's dot product with the neighborhood *in the same
/// orientation*, so the impulse response is the kernel reversed.
/// Everything but that orientation — boundary handling, kernel centering,
/// channels and image type — is shared with `ImageConvolve` through
/// [`spatial_filter_ast`].
pub fn image_correlate_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() < 2 {
    return Err(InterpreterError::EvaluationError(
      "ImageCorrelate expects at least 2 arguments".into(),
    ));
  }
  spatial_filter_ast("ImageCorrelate", args, &args[1])
}

/// ImageConvolve[img, kernel] — 2D convolution per channel with
/// replicated boundary. Convolution reflects the kernel through its
/// center before the dot product (so the impulse response *is* the
/// kernel, matching `ListConvolve` against `ListCorrelate`); the
/// filtering itself is [`spatial_filter_ast`], shared with
/// `ImageCorrelate`. A symmetric kernel — `GaussianMatrix`, `BoxMatrix`,
/// `DiskMatrix` — makes the two identical.
pub fn image_convolve_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() < 2 {
    return Err(InterpreterError::EvaluationError(
      "ImageConvolve expects at least 2 arguments".into(),
    ));
  }
  // A kernel that isn't a rectangular numeric matrix can't be reflected;
  // hand it to the filter unchanged so it reports/echoes it the same way
  // ImageCorrelate would.
  let kernel = reverse_kernel(&args[1]).unwrap_or_else(|| args[1].clone());
  spatial_filter_ast("ImageConvolve", args, &kernel)
}

/// Reflect a rank-2 kernel through its center (reverse both the row order
/// and each row's column order). `None` for anything that is not a
/// rectangular matrix — the entries themselves are left alone, so a kernel
/// written with rationals (`BoxMatrix[1]/9`) reflects like any other and
/// non-numeric entries are still rejected downstream, by the filter.
fn reverse_kernel(kernel: &Expr) -> Option<Expr> {
  let Expr::List(rows) = kernel else {
    return None;
  };
  let Some(Expr::List(first)) = rows.first() else {
    return None;
  };
  let cols = first.len();
  let mut out: Vec<Expr> = Vec::with_capacity(rows.len());
  for row in rows.iter().rev() {
    let Expr::List(items) = row else {
      return None;
    };
    if items.len() != cols {
      return None;
    }
    out.push(Expr::List(items.iter().rev().cloned().collect()));
  }
  Some(Expr::List(out.into()))
}

/// Read a rectangular numeric matrix (nested list of lists of numbers)
/// into row-major order, shared by `ImageConvolve`/`ImageCorrelate`'s
/// kernel argument and `ImageDeconvolve`'s point-spread-function argument.
/// `None` for anything that is not a non-empty rectangular matrix.
fn parse_numeric_matrix(expr: &Expr) -> Option<(usize, usize, Vec<f64>)> {
  let Expr::List(rows) = expr else {
    return None;
  };
  if rows.is_empty() {
    return None;
  }
  let krows = rows.len();
  let Expr::List(first) = &rows[0] else {
    return None;
  };
  let kcols = first.len();
  if kcols == 0 {
    return None;
  }
  let mut matrix = Vec::with_capacity(krows * kcols);
  for row in rows {
    let Expr::List(items) = row else {
      return None;
    };
    if items.len() != kcols {
      return None;
    }
    for v in items {
      matrix.push(expr_to_f64(v).ok()?);
    }
  }
  Some((krows, kcols, matrix))
}

/// The value bound to `key -> …` among a call's trailing option arguments,
/// written as `Rule` or `RuleDelayed`.
fn option_value<'a>(opts: &'a [Expr], key: &str) -> Option<&'a Expr> {
  opts.iter().find_map(|o| match o {
    Expr::Rule {
      pattern,
      replacement,
    }
    | Expr::RuleDelayed {
      pattern,
      replacement,
    } if matches!(pattern.as_ref(), Expr::Identifier(k) if k == key) => {
      Some(replacement.as_ref())
    }
    _ => None,
  })
}

/// ImageDeconvolve[image, ker] / ImageDeconvolve[image, ker, opts] —
/// restores an image blurred by point-spread function `ker`, undoing what
/// `ImageConvolve[image, ker]` would have done.
///
/// Wolfram's implementation (`Image`FilteringDump`iImageDeconvolve`)
/// prepares its inputs and then runs, per channel, the spectral core of
/// `ListDeconvolve` (methods "DampedLS", "Tikhonov", "TSVD", "Wiener"; the
/// iterative ones are not implemented and stay unevaluated):
///
/// - a kernel dimension of even length grows by a zero row on top or a zero
///   column on the right; a kernel narrower than 3 is zero-padded to 3,
///   the extra row going on top and the extra column on the left first
///   (and, a quirk reproduced here, its other axis then loses its last
///   row or column);
/// - an image narrower than 3, or one whose kernel had an even dimension,
///   is padded by one pixel on every side with the `Padding` mode (default
///   `"Reversed"`), and that border is cropped off the result;
/// - the result takes the image's type back: real types keep machine-float
///   (`Real32`-rounded) values, integer types round them.
pub fn image_deconvolve_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() < 2 {
    return Err(InterpreterError::EvaluationError(
      "ImageDeconvolve expects at least 2 arguments".into(),
    ));
  }
  let fail = || Ok(unevaluated("ImageDeconvolve", args));
  let Expr::Image {
    color_space,
    display_size: _,
    width,
    height,
    channels,
    data,
    image_type,
  } = &args[0]
  else {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "ImageDeconvolve::imginv: Expecting an image instead of ",
      &args[0],
      ".",
    ));
    return fail();
  };
  let Some((mut krows, mut kcols, mut kernel)) = parse_numeric_matrix(&args[1])
  else {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "ImageDeconvolve::klinv: Expecting an Image object or an array of real numbers of rank 2 or 3 instead of ",
      &args[1],
      ".",
    ));
    return fail();
  };
  let w = *width as usize;
  let h = *height as usize;
  let ch = *channels as usize;
  if krows > h || kcols > w {
    crate::emit_message(
      "ImageDeconvolve::kldims: The dimensions of a kernel cannot be larger than the dimensions of an image.",
    );
    return fail();
  }
  let opts = &args[2..];
  let padding = match option_value(opts, "Padding") {
    None => "Reversed".to_string(),
    Some(Expr::Identifier(a)) if a == "Automatic" => "Reversed".to_string(),
    Some(Expr::String(m))
      if matches!(
        m.as_str(),
        "Fixed" | "Periodic" | "Reflected" | "Reversed"
      ) =>
    {
      m.clone()
    }
    Some(other) => {
      if let Some(v) = crate::functions::math_ast::try_eval_to_f64(other) {
        format!("{v}")
      } else {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "ImageDeconvolve::padding: The value of the option Padding -> ",
          other,
          " should be one of \"Fixed\", \"Periodic\", \"Reversed\", \"Reflected\", GrayLevel[level] or c, where c is any machine-sized number.",
        ));
        return fail();
      }
    }
  };
  let Some(settings) =
    crate::functions::list_deconvolve::method_settings("ImageDeconvolve", opts)
  else {
    return fail();
  };

  // The kernel: even dimensions grow by a zero row on top / a zero column
  // on the right, then dimensions below 3 are padded towards 3.
  let even = krows % 2 == 0 || kcols % 2 == 0;
  // Pads (or, for a negative amount, trims) the kernel on each side.
  let grow = |kernel: &[f64],
              (rows, cols): (usize, usize),
              (top, bottom, left, right): (isize, isize, isize, isize)|
   -> (usize, usize, Vec<f64>) {
    let nr = (rows as isize + top + bottom).max(0) as usize;
    let nc = (cols as isize + left + right).max(0) as usize;
    let mut out = vec![0.0; nr * nc];
    for r in 0..nr {
      for c in 0..nc {
        let (sr, sc) = (r as isize - top, c as isize - left);
        if (0..rows as isize).contains(&sr) && (0..cols as isize).contains(&sc)
        {
          out[r * nc + c] = kernel[sr as usize * cols + sc as usize];
        }
      }
    }
    (nr, nc, out)
  };
  (krows, kcols, kernel) = grow(
    &kernel,
    (krows, kcols),
    (
      isize::from(krows % 2 == 0),
      0,
      0,
      isize::from(kcols % 2 == 0),
    ),
  );
  // Wolfram pads `{{⌊w/2⌋, ⌊(w-1)/2⌋}, {⌊(h-1)/2⌋, ⌊h/2⌋}}` with w, h the
  // shortfall below 3 — so an axis that is long enough (shortfall 0) loses
  // its last column or row.
  let (dw, dh) = (
    3isize - (kcols as isize).min(3),
    3isize - (krows as isize).min(3),
  );
  if dw > 0 || dh > 0 {
    (krows, kcols, kernel) = grow(
      &kernel,
      (krows, kcols),
      (
        dh.div_euclid(2),
        (dh - 1).div_euclid(2),
        dw.div_euclid(2),
        (dw - 1).div_euclid(2),
      ),
    );
  }

  // The image, padded by one pixel when it is small or the kernel was even.
  let pad = usize::from(w < 3 || h < 3 || even);
  let (pw, ph) = (w + 2 * pad, h + 2 * pad);
  let fill = padding.parse::<f64>().ok();
  let mut out_data = vec![0.0_f64; data.len()];
  for c in 0..ch {
    let mut plane = vec![0.0; pw * ph];
    for y in 0..ph {
      for x in 0..pw {
        let sy = image_pad_source(&padding, y as i64 - pad as i64, h as i64);
        let sx = image_pad_source(&padding, x as i64 - pad as i64, w as i64);
        plane[y * pw + x] = match (sy, sx, fill) {
          (Some(sy), Some(sx), _) => {
            data[(sy as usize * w + sx as usize) * ch + c]
          }
          (_, _, Some(v)) => {
            let (iy, ix) = (y as i64 - pad as i64, x as i64 - pad as i64);
            if (0..h as i64).contains(&iy) && (0..w as i64).contains(&ix) {
              data[(iy as usize * w + ix as usize) * ch + c]
            } else {
              v
            }
          }
          _ => 0.0,
        };
      }
    }
    let restored = crate::functions::list_deconvolve::deconvolve_array(
      &[krows, kcols],
      &kernel,
      &[ph, pw],
      &plane,
      settings,
    );
    for y in 0..h {
      for x in 0..w {
        out_data[(y * w + x) * ch + c] = restored[(y + pad) * pw + x + pad];
      }
    }
  }
  // Back to the image's type: integer types round the values in their own
  // units, real types keep Real32-rounded values.
  let quantize = |levels: f64| {
    move |v: f64| (v * levels).round().clamp(0.0, levels) / levels
  };
  match image_type {
    ImageType::Real64 | ImageType::Real32 => {
      for v in &mut out_data {
        *v = *v as f32 as f64;
      }
    }
    ImageType::Byte => {
      for v in &mut out_data {
        *v = quantize(255.0)(*v);
      }
    }
    ImageType::Bit16 => {
      for v in &mut out_data {
        *v = quantize(65535.0)(*v);
      }
    }
    ImageType::Bit => {
      for v in &mut out_data {
        *v = quantize(1.0)(*v);
      }
    }
  }
  Ok(Expr::Image {
    color_space: *color_space,
    display_size: None,
    width: *width,
    height: *height,
    channels: *channels,
    data: Arc::new(out_data),
    image_type: *image_type,
  })
}

/// The kernel filtering shared by `ImageCorrelate` and `ImageConvolve`:
/// per channel, each output pixel is the dot product of `kernel` with the
/// surrounding neighborhood, with the boundary extended by replication.
/// The kernel's center sits at floor(rows/2), floor(cols/2). Channels and
/// image_type are preserved and output values are not clamped.
///
/// `head` and `args` are the *caller's* head and arguments, used for
/// messages and for echoing an unevaluated call; `kernel` is the matrix to
/// filter with, which convolution passes reflected (see
/// [`image_convolve_ast`]).
fn spatial_filter_ast(
  head: &str,
  args: &[Expr],
  kernel_expr: &Expr,
) -> Result<Expr, InterpreterError> {
  let Expr::Image {
    color_space: _,
    display_size: _,
    width,
    height,
    channels,
    data,
    image_type,
  } = &args[0]
  else {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      &format!("{head}::imginv: Expecting an image or graphics instead of "),
      &args[0],
      ".",
    ));
    return Ok(unevaluated(head, args));
  };

  // Parse the kernel: a 1D or 2D nested list of numbers.
  let Expr::List(rows) = kernel_expr else {
    return Ok(unevaluated(head, args));
  };
  if rows.is_empty() {
    return Ok(args[0].clone());
  }
  let krows = rows.len();
  let kcols = match &rows[0] {
    Expr::List(items) => items.len(),
    _ => 0,
  };
  if kcols == 0 {
    return Ok(args[0].clone());
  }
  let mut kernel = Vec::with_capacity(krows * kcols);
  for row in rows {
    let Expr::List(items) = row else {
      return Ok(unevaluated(head, args));
    };
    if items.len() != kcols {
      return Ok(unevaluated(head, args));
    }
    for v in items {
      kernel.push(expr_to_f64(v)?);
    }
  }
  let cy = krows / 2;
  let cx = kcols / 2;

  let w = *width as usize;
  let h = *height as usize;
  let ch = *channels as usize;
  let Some(padding) = FilterPadding::from_options(&args[2..], ch) else {
    return Ok(unevaluated(head, args));
  };
  let mut new_data = vec![0.0_f64; data.len()];
  for c_idx in 0..ch {
    for y in 0..h {
      for x in 0..w {
        let mut sum = 0.0;
        for ky in 0..krows {
          let sy = y as i64 + ky as i64 - cy as i64;
          for kx in 0..kcols {
            let sx = x as i64 + kx as i64 - cx as i64;
            let value = match &padding {
              FilterPadding::Mode(mode) => {
                let sy = image_pad_source(mode, sy, h as i64).unwrap_or(0);
                let sx = image_pad_source(mode, sx, w as i64).unwrap_or(0);
                data[(sy as usize * w + sx as usize) * ch + c_idx]
              }
              FilterPadding::Constant(fill) => {
                if (0..h as i64).contains(&sy) && (0..w as i64).contains(&sx) {
                  data[(sy as usize * w + sx as usize) * ch + c_idx]
                } else {
                  fill[c_idx]
                }
              }
            };
            sum += kernel[ky * kcols + kx] * value;
          }
        }
        new_data[(y * w + x) * ch + c_idx] = sum;
      }
    }
  }
  Ok(Expr::Image {
    color_space: None,
    display_size: None,
    width: *width,
    height: *height,
    channels: *channels,
    data: Arc::new(new_data),
    image_type: *image_type,
  })
}

/// How a neighborhood filter extends an image past its border: one of the
/// `ImagePad` extension modes (`"Fixed"`, the default, `"Reversed"`,
/// `"Reflected"`, `"Periodic"`), or a constant gray level or color.
enum FilterPadding {
  Mode(&'static str),
  Constant(Vec<f64>),
}

impl FilterPadding {
  /// Read the `Padding` option among `opts`; `None` for a value the
  /// filters do not support (such as `Padding -> None`).
  fn from_options(opts: &[Expr], channels: usize) -> Option<Self> {
    let Some(value) = option_value(opts, "Padding") else {
      return Some(FilterPadding::Mode("Fixed"));
    };
    match value {
      Expr::String(s) | Expr::Identifier(s) => {
        ["Fixed", "Reversed", "Reflected", "Periodic"]
          .into_iter()
          .find(|m| m == s)
          .map(FilterPadding::Mode)
      }
      Expr::List(items) if items.len() == channels => items
        .iter()
        .map(crate::functions::math_ast::try_eval_to_f64)
        .collect::<Option<Vec<f64>>>()
        .map(FilterPadding::Constant),
      other => crate::functions::math_ast::try_eval_to_f64(other)
        .map(|v| FilterPadding::Constant(vec![v; channels])),
    }
  }
}

/// GaussianFilter[arg, sigma] — stub. Real Gaussian filtering for
/// images/arrays/videos is not implemented yet; this stub matches
/// wolframscript's GaussianFilter::arg1 warning for inputs that are
/// neither image nor list.
pub fn gaussian_filter_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() < 2 {
    let valid =
      matches!(args.first(), Some(Expr::Image { .. } | Expr::List(_)));
    if !valid && !args.is_empty() {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "GaussianFilter::arg1: The first argument ",
        &args[0],
        " should be a rectangular array, image or video.",
      ));
    }
    return Ok(unevaluated("GaussianFilter", args));
  }
  // Parse the radius specification from the second argument. A plain
  // number `r` (exact ones such as `5/2` included) gives a kernel of
  // half-width `Round[r]` and standard deviation `r/2`; the pair
  // `{r, sigma}` sets the deviation explicitly. Any other list shape is
  // left for a caller to make sense of, so it echoes rather than reporting
  // a radius that may be valid.
  let number = |e: &Expr| {
    expr_to_f64_opt(e).or_else(|| {
      crate::functions::math_ast::try_eval_to_f64(e).filter(|v| v.is_finite())
    })
  };
  let axis = match &args[1] {
    Expr::List(items) if items.len() == 2 => {
      let (Some(radius), Some(sigma)) = (number(&items[0]), number(&items[1]))
      else {
        return Ok(unevaluated("GaussianFilter", args));
      };
      if sigma <= 0.0 {
        return Ok(unevaluated("GaussianFilter", args));
      }
      GaussianAxis {
        radius: kernel_half_width(radius),
        sigma,
      }
    }
    Expr::List(_) => {
      return Ok(unevaluated("GaussianFilter", args));
    }
    other => {
      if let Some(radius) = number(other) {
        gaussian_axis_from_radius(radius)
      } else {
        crate::emit_message(&crate::syntax::format_message_pieces(&[
crate::syntax::MessagePiece::Text("GaussianFilter::bdrad: The radius specification ".to_string()),
crate::syntax::MessagePiece::Expr(other),
crate::syntax::MessagePiece::Text(" must be a non-complex number or a nonempty list of non-complex numbers.".to_string()),
]));
        return Ok(unevaluated("GaussianFilter", args));
      }
    }
  };
  let (radius, sigma) = (axis.radius, axis.sigma);

  // A half-width past the machine integers (`kernel_half_width` saturates)
  // names a kernel wolframscript cannot size; one that fits but outgrows
  // memory fails as it does there.
  if radius >= i64::MAX as usize {
    use crate::syntax::MessagePiece;
    let call = unevaluated(
      "GaussianFilter",
      &[args[0].clone(), args[1].clone(), Expr::List(vec![].into())],
    );
    crate::emit_message(&crate::syntax::format_message_pieces(&[
      MessagePiece::Text("GaussianFilter::size: ".into()),
      MessagePiece::Expr(&call),
      MessagePiece::Text(
        " corresponds to a kernel with dimensions that are not all \
         machine-sized integers."
          .into(),
      ),
    ]));
    return Ok(unevaluated("GaussianFilter", args));
  }
  crate::evaluator::reserve_memory((2 * radius as u128 + 1) * 8)?;

  let kernel = gaussian_filter_kernel(radius, sigma);

  // Scalar volume: the separable kernel runs along each of the three axes.
  // Like an image, an integer-typed volume filters to real voxels.
  if let Some((dims, channels, vals, mut opts)) =
    image3d_channel_volume(&args[0])
  {
    let cur = convolve_volume_separable(
      dims,
      channels,
      &vals,
      [&kernel, &kernel, &kernel],
    );
    if matches!(
      image3d_positional_type(&opts),
      Some(ImageType::Bit | ImageType::Byte | ImageType::Bit16)
    ) {
      opts.remove(0);
    }
    return Ok(image3d_from_channels(dims, channels, &cur, opts));
  }

  // List input (1D).
  if let Expr::List(items) = &args[0] {
    let data: Vec<f64> = items
      .iter()
      .filter_map(crate::functions::math_ast::try_eval_to_f64)
      .collect();
    if data.len() != items.len() {
      return Ok(unevaluated("GaussianFilter", args));
    }
    let result =
      crate::functions::math_ast::convolve_edge_padded(&data, &kernel);
    return Ok(Expr::List(result.into_iter().map(Expr::Real).collect()));
  }

  // Image input: the same radius applies along both axes. Unlike `Blur`,
  // the result is never quantized back onto an integer image's grid;
  // wolframscript hands back `"Real32"` pixels for every integer type.
  if let Some(mut filtered) = gaussian_filter_image(&args[0], axis, axis) {
    if let Expr::Image { image_type, .. } = &mut filtered
      && *image_type != ImageType::Real64
    {
      *image_type = ImageType::Real32;
    }
    return Ok(filtered);
  }

  crate::emit_message(&crate::syntax::format_message_with_expr(
    "GaussianFilter::arg1: The first argument ",
    &args[0],
    " should be a rectangular array, image or video.",
  ));
  Ok(unevaluated("GaussianFilter", args))
}

/// Round a filtered image back onto the grid its type can store, as
/// `Blur` and `Sharpen` do. A `"Byte"` image holds whole values in
/// `0..255` and a `"Bit16"` image whole values in `0..65535`, so a filter
/// result is rounded and clipped to that range. A `"Bit"` image cannot
/// represent a blur at all, so it is promoted to `"Real32"` instead of
/// being flattened back to two levels. Real images are left alone.
fn requantize_filtered(mut image: Expr) -> Expr {
  let Expr::Image {
    data, image_type, ..
  } = &mut image
  else {
    return image;
  };
  let levels = match image_type {
    ImageType::Byte => 255.0,
    ImageType::Bit16 => 65535.0,
    ImageType::Bit => {
      *image_type = ImageType::Real32;
      return image;
    }
    ImageType::Real32 | ImageType::Real64 => {
      return image;
    }
  };
  *data = Arc::new(
    data
      .iter()
      .map(|value| (value * levels).round().clamp(0.0, levels) / levels)
      .collect(),
  );
  image
}

/// The half-width and standard deviation of a separable Gaussian filter
/// along one axis.
#[derive(Clone, Copy)]
struct GaussianAxis {
  radius: usize,
  sigma: f64,
}

/// Turn a `Blur`/`GaussianFilter` pixel radius into the kernel it names:
/// half-width `Round[r]` (a half rounding up) and standard deviation
/// `r/2`, as wolframscript does. A radius below 1/2 filters with nothing,
/// leaving the image untouched.
fn gaussian_axis_from_radius(radius: f64) -> GaussianAxis {
  let half_width = kernel_half_width(radius);
  if half_width == 0 {
    return GaussianAxis {
      radius: 0,
      sigma: 0.0,
    };
  }
  GaussianAxis {
    radius: half_width,
    sigma: radius / 2.0,
  }
}

/// Apply a separable discrete-Gaussian filter to an image: `horizontal`
/// convolves each row, `vertical` each resulting column. Both passes
/// pad by repeating the edge pixel, matching wolframscript's default
/// `Padding -> "Fixed"`. Returns `None` for a non-image argument.
fn gaussian_filter_image(
  image: &Expr,
  vertical: GaussianAxis,
  horizontal: GaussianAxis,
) -> Option<Expr> {
  let Expr::Image {
    color_space: _,
    display_size: _,
    width,
    height,
    channels,
    data,
    image_type,
  } = image
  else {
    return None;
  };
  let w = *width as usize;
  let h = *height as usize;
  let ch = *channels as usize;
  if w == 0 || h == 0 {
    return Some(image.clone());
  }
  let row_kernel = gaussian_filter_kernel(horizontal.radius, horizontal.sigma);
  let column_kernel = gaussian_filter_kernel(vertical.radius, vertical.sigma);

  let mut out: Vec<f64> = vec![0.0; data.len()];
  for c_idx in 0..ch {
    let mut row_filtered: Vec<f64> = vec![0.0; w * h];
    for y in 0..h {
      let row: Vec<f64> =
        (0..w).map(|x| data[(y * w + x) * ch + c_idx]).collect();
      let filtered =
        crate::functions::math_ast::convolve_edge_padded(&row, &row_kernel);
      for x in 0..w {
        row_filtered[y * w + x] = filtered[x];
      }
    }
    for x in 0..w {
      let col: Vec<f64> = (0..h).map(|y| row_filtered[y * w + x]).collect();
      let filtered =
        crate::functions::math_ast::convolve_edge_padded(&col, &column_kernel);
      for y in 0..h {
        out[(y * w + x) * ch + c_idx] = filtered[y];
      }
    }
  }
  Some(Expr::Image {
    color_space: None,
    display_size: None,
    width: *width,
    height: *height,
    channels: *channels,
    data: Arc::new(out),
    image_type: *image_type,
  })
}

/// Build the 1D Gaussian-filter kernel of half-width `radius` and
/// standard deviation `sigma` using the Bessel-based discrete
/// Gaussian: `T_k(t) = exp(-t)·I_k(t)` with `t = sigma²`. The kernel is
/// emitted for `k ∈ [-radius, radius]` and normalized to sum to 1 —
/// this matches wolframscript's `GaussianMatrix[{radius, sigma}]`
/// values byte-for-byte (e.g. `{0.0994, 0.8012, 0.0994}` for r=1).
fn gaussian_filter_kernel(radius: usize, sigma: f64) -> Vec<f64> {
  let half = discrete_gaussian(sigma * sigma, radius);
  let mut kernel: Vec<f64> =
    half[1..].iter().rev().chain(half.iter()).copied().collect();
  let sum: f64 = kernel.iter().sum();
  if sum > 0.0 {
    for v in &mut kernel {
      *v /= sum;
    }
  }
  kernel
}

/// The discrete Gaussian `T(k) = e^-t I_k(t)` for `k = 0..=kmax`.
///
/// Where `I_k(t)` fits in a machine number it is evaluated directly. Beyond
/// that (`t` past about 700, i.e. a standard deviation past about 26) the
/// factors `e^-t` and `I_k(t)` underflow and overflow, so the values come from
/// Miller's backward recurrence `I_(k-1) = I_(k+1) + 2 k / t I_k`, normalized
/// by `I_0 + 2 sum I_k = e^t`, which yields `T(k)` without forming either.
fn discrete_gaussian(t: f64, kmax: usize) -> Vec<f64> {
  if t <= 700.0 {
    let exp_neg_t = (-t).exp();
    return (0..=kmax)
      .map(|k| exp_neg_t * crate::functions::math_ast::bessel_i(k as f64, t))
      .collect();
  }
  // T(k) falls off like e^(-k^2 / (2 t)): start far enough beyond both the
  // requested orders and the bulk of the distribution.
  let start = kmax.max(t.sqrt() as usize * 40) + 60;
  let mut values = vec![0.0; start + 2];
  values[start] = 1e-300;
  for k in (1..=start).rev() {
    values[k - 1] = values[k + 1] + 2.0 * k as f64 / t * values[k];
    if values[k - 1] > 1e250 {
      // Rescale to keep the recurrence finite; the ratios are what matter.
      for v in &mut values[k - 1..] {
        *v *= 1e-250;
      }
    }
  }
  let total = values[0] + 2.0 * values[1..].iter().sum::<f64>();
  values.truncate(kmax + 1);
  for v in &mut values {
    *v /= total;
  }
  values
}

/// GaussianMatrix[r] / GaussianMatrix[{r, sigma}] — produce the
/// (2r+1)×(2r+1) discrete Gaussian matrix. The matrix is the outer
/// product of the 1D discrete-Gaussian kernel (`gaussian_filter_kernel`)
/// with itself, matching wolframscript byte-for-byte. With the integer
/// form `GaussianMatrix[r]`, the standard deviation defaults to `r/2`.
/// A GaussianMatrix radius: a non-negative number, rounded half up to the
/// matrix's radius (its standard deviation stays half the number given).
fn gaussian_matrix_radius(e: &Expr) -> Option<usize> {
  crate::functions::math_ast::try_eval_to_f64(e)
    .filter(|v| *v >= 0.0 && v.is_finite())
    .map(|v| (v + 0.5).floor() as usize)
}

pub fn gaussian_matrix_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  // The radius is the argument itself or the first part of {r, σ}.
  let radius = match args.first() {
    Some(Expr::List(spec)) if spec.len() == 2 => &spec[0],
    Some(Expr::List(spec)) if spec.len() == 1 => &spec[0],
    Some(r) => r,
    None => return Ok(symbolic_gaussian_matrix(args)),
  };
  if let Some(result) =
    crate::evaluator::dispatch::linear_algebra_functions::check_kernel_size(
      "GaussianMatrix",
      args,
      radius,
    )
  {
    return result;
  }
  // GaussianMatrix[{{r1, r2}}] / GaussianMatrix[{{r1, r2}, σ}] /
  // GaussianMatrix[{{r1, r2}, {σ1, σ2}}]: a separate radius (and standard
  // deviation, by default half the radius) along the rows and the columns.
  if args.len() == 1
    && let Expr::List(spec) = &args[0]
    && (1..=2).contains(&spec.len())
    && let Expr::List(radii) = &spec[0]
    && radii.len() == 2
  {
    let radius = gaussian_matrix_radius;
    let positive = |e: &Expr| expr_to_f64_opt(e).filter(|v| *v >= 0.0);
    let (Some(r1), Some(r2)) = (radius(&radii[0]), radius(&radii[1])) else {
      return Ok(symbolic_gaussian_matrix(args));
    };
    let half = |e: &Expr| {
      crate::functions::math_ast::try_eval_to_f64(e).unwrap_or(0.0) / 2.0
    };
    let sigmas = match spec.get(1) {
      None => Some((half(&radii[0]), half(&radii[1]))),
      Some(Expr::List(s)) if s.len() == 2 => {
        positive(&s[0]).zip(positive(&s[1]))
      }
      Some(s) => positive(s).map(|v| (v, v)),
    };
    let Some((s1, s2)) = sigmas.filter(|(a, b)| *a >= 0.0 && *b >= 0.0) else {
      return Ok(symbolic_gaussian_matrix(args));
    };
    // (Without spread the kernel is the unit impulse at its center.)
    let kernel = |r: usize, s: f64| {
      if s == 0.0 {
        (0..=2 * r).map(|i| f64::from(u8::from(i == r))).collect()
      } else {
        gaussian_filter_kernel(r, s)
      }
    };
    let rows = kernel(r1, s1);
    let cols = kernel(r2, s2);
    return Ok(Expr::List(
      rows
        .iter()
        .map(|&a| Expr::List(cols.iter().map(|&b| Expr::Real(a * b)).collect()))
        .collect(),
    ));
  }
  // Resolve radius and sigma from the single argument.
  let (radius, sigma): (usize, f64) = match &args[0] {
    // GaussianMatrix[{r, sigma}]
    Expr::List(spec) if spec.len() == 2 => {
      let Some(r) = gaussian_matrix_radius(&spec[0]) else {
        return Ok(symbolic_gaussian_matrix(args));
      };
      let s = match expr_to_f64_opt(&spec[1]) {
        Some(v) if v >= 0.0 => v,
        _ => return Ok(symbolic_gaussian_matrix(args)),
      };
      (r, s)
    }
    // GaussianMatrix[r]; sigma defaults to r/2.
    other => match (
      gaussian_matrix_radius(other),
      crate::functions::math_ast::try_eval_to_f64(other),
    ) {
      (Some(r), Some(v)) => (r, v / 2.0),
      _ => return Ok(symbolic_gaussian_matrix(args)),
    },
  };

  // Without spread the kernel is the unit impulse at its center.
  if sigma == 0.0 && args.len() == 1 {
    let n = 2 * radius + 1;
    return Ok(Expr::List(
      (0..n)
        .map(|i| {
          Expr::List(
            (0..n)
              .map(|j| {
                Expr::Real(if i == radius && j == radius { 1.0 } else { 0.0 })
              })
              .collect(),
          )
        })
        .collect(),
    ));
  }
  if sigma <= 0.0 {
    return Ok(symbolic_gaussian_matrix(args));
  }

  // GaussianMatrix[r, {n1, n2}]: derivative orders along rows and columns;
  // a single order `n` is `{n, n}`.
  if let Some(orders) = args.get(1) {
    let order = |e: &Expr| match e {
      Expr::Integer(n) if *n >= 0 && *n <= u32::MAX as i128 => Some(*n as u32),
      _ => None,
    };
    let orders: Option<Vec<u32>> = match orders {
      Expr::List(ns) => ns.iter().map(order).collect(),
      single => order(single).map(|n| vec![n, n]),
    };
    return Ok(match orders.as_deref() {
      Some(&[n1, n2]) => gaussian_derivative_matrix(radius, sigma, n1, n2),
      // Orders for a higher-rank array are not implemented.
      Some(_) => symbolic_gaussian_matrix(args),
      None => {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "GaussianMatrix::ilsmn: Single or list of non-negative \
           machine-sized integers expected at position 2 of ",
          &symbolic_gaussian_matrix(args),
          ".",
        ));
        symbolic_gaussian_matrix(args)
      }
    });
  }

  let kernel = gaussian_filter_kernel(radius, sigma);
  let rows: Vec<Expr> = kernel
    .iter()
    .map(|&a| {
      Expr::List(
        kernel
          .iter()
          .map(|&b| Expr::Real(a * b))
          .collect::<Vec<_>>()
          .into(),
      )
    })
    .collect::<Vec<_>>();
  Ok(Expr::List(rows.into()))
}

/// The 1-D factor of order `n` of a Gaussian derivative matrix: the
/// discrete Gaussian `T(k) = e^-t I_|k|(t)` (`t = sigma^2`) for `n = 0`,
/// normalized over the window, and otherwise the central difference applied
/// `n` times to the untruncated `T`,
/// `sum_i (-1)^i Binomial[n, i] T(k + n - 2 i) / 2^n`.
fn gaussian_derivative_factor(radius: usize, sigma: f64, n: u32) -> Vec<f64> {
  if n == 0 {
    return gaussian_filter_kernel(radius, sigma);
  }
  let n = n as i64;
  let values = discrete_gaussian(sigma * sigma, radius + n as usize);
  let discrete = |k: i64| values[k.unsigned_abs() as usize];
  let scale = 2f64.powi(n as i32);
  // The factor is even or odd with `n`: computed for `k >= 0` and mirrored,
  // so that symmetric entries agree to the last bit.
  let half: Vec<f64> = (0..=radius as i64)
    .map(|k| {
      // An odd factor vanishes at the center; the sum would leave rounding.
      if k == 0 && n % 2 == 1 {
        return 0.0;
      }
      let mut binomial = 1.0;
      let mut sum = 0.0;
      for i in 0..=n {
        let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
        sum += sign * binomial * discrete(k + n - 2 * i);
        binomial = binomial * (n - i) as f64 / (i + 1) as f64;
      }
      sum / scale
    })
    .collect();
  let mirror = if n % 2 == 0 { 1.0 } else { -1.0 };
  half[1..]
    .iter()
    .rev()
    .map(|v| mirror * v)
    .chain(half.iter().copied())
    .collect()
}

/// `GaussianMatrix[{r, sigma}, {n1, n2}]`, as wolframscript builds it: the
/// outer product of the row factor of order `n1` and the column factor of
/// order `n2` (`gaussian_derivative_factor`), less its mean when both
/// orders are even (an odd one already sums to zero), scaled so that
/// `sum M[i, j] i^n1 j^n2 = (-1)^(n1+n2) n1! n2!` over the offsets `i, j`
/// from the center. Derivatives of a constant vanish and those of the
/// matching monomial come out exactly.
fn gaussian_derivative_matrix(
  radius: usize,
  sigma: f64,
  n1: u32,
  n2: u32,
) -> Expr {
  Expr::List(
    gaussian_derivative_values(radius, sigma, n1, n2)
      .into_iter()
      .map(|row| Expr::List(row.into_iter().map(Expr::Real).collect()))
      .collect(),
  )
}

/// The entries of `GaussianMatrix[{radius, sigma}, {n1, n2}]`, row by row
/// (see `gaussian_derivative_matrix`).
fn gaussian_derivative_values(
  radius: usize,
  sigma: f64,
  n1: u32,
  n2: u32,
) -> Vec<Vec<f64>> {
  let rows = gaussian_derivative_factor(radius, sigma, n1);
  let cols = gaussian_derivative_factor(radius, sigma, n2);
  let mut m: Vec<Vec<f64>> = rows
    .iter()
    .map(|a| cols.iter().map(|b| a * b).collect())
    .collect();
  if n1 + n2 > 0 {
    let size = (2 * radius + 1) as f64;
    let mean = if n1.is_multiple_of(2) && n2.is_multiple_of(2) {
      m.iter().flatten().sum::<f64>() / (size * size)
    } else {
      0.0
    };
    let offset = |i: usize| i as f64 - radius as f64;
    let mut moment = 0.0;
    for (i, row) in m.iter_mut().enumerate() {
      for (j, v) in row.iter_mut().enumerate() {
        *v -= mean;
        moment += *v * offset(i).powi(n1 as i32) * offset(j).powi(n2 as i32);
      }
    }
    let factorial = |n: u32| (1..=n).map(f64::from).product::<f64>();
    let sign = if (n1 + n2).is_multiple_of(2) {
      1.0
    } else {
      -1.0
    };
    let scale = sign * factorial(n1) * factorial(n2) / moment;
    for v in m.iter_mut().flatten() {
      *v *= scale;
    }
  }
  m
}

/// The 1-D second-derivative Gaussian kernel: the order-2 factor
/// (`gaussian_derivative_factor`) less its mean, scaled so that
/// `sum K[k] k^2 = 2` over the offsets `k` from the center — the 1-D
/// counterpart of `GaussianMatrix[{r, sigma}, {2, 0}]`.
fn gaussian_second_derivative_kernel(radius: usize, sigma: f64) -> Vec<f64> {
  let mut kernel = gaussian_derivative_factor(radius, sigma, 2);
  let mean = kernel.iter().sum::<f64>() / kernel.len() as f64;
  let mut moment = 0.0;
  for (i, v) in kernel.iter_mut().enumerate() {
    *v -= mean;
    let k = i as f64 - radius as f64;
    moment += *v * k * k;
  }
  if moment != 0.0 {
    for v in &mut kernel {
      *v *= 2.0 / moment;
    }
  }
  kernel
}

/// Correlate a `w`×`h` plane with a square `kernel` of odd side, repeating
/// the edge pixels beyond the border.
fn convolve_plane_edge_padded(
  plane: &[f64],
  w: usize,
  h: usize,
  kernel: &[Vec<f64>],
) -> Vec<f64> {
  let radius = (kernel.len() / 2) as isize;
  let clamp = |v: isize, n: usize| v.clamp(0, n as isize - 1) as usize;
  let mut out = vec![0.0; w * h];
  for y in 0..h {
    for x in 0..w {
      let mut sum = 0.0;
      for (i, row) in kernel.iter().enumerate() {
        let yy = clamp(y as isize + i as isize - radius, h);
        for (j, k) in row.iter().enumerate() {
          let xx = clamp(x as isize + j as isize - radius, w);
          sum += k * plane[yy * w + xx];
        }
      }
      out[y * w + x] = sum;
    }
  }
  out
}

/// LaplacianGaussianFilter[data, r] / LaplacianGaussianFilter[data, {r, σ}]
/// — convolve with the Laplacian of a Gaussian of pixel radius `r`
/// (standard deviation `r/2` unless given):
/// `GaussianMatrix[{r, σ}, {2, 0}] + GaussianMatrix[{r, σ}, {0, 2}]` for
/// images and matrices, and the second-derivative Gaussian kernel for a
/// vector. Padding repeats the edge values; integer images come back as
/// `"Real32"`, like `GaussianFilter`.
pub fn laplacian_gaussian_filter_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let unevaluated = || Ok(unevaluated("LaplacianGaussianFilter", args));
  if args.len() != 2 {
    return unevaluated();
  }
  let number = |e: &Expr| {
    crate::functions::math_ast::try_eval_to_f64(e).filter(|v| v.is_finite())
  };
  let axis = match &args[1] {
    Expr::List(spec) if spec.len() == 2 => {
      match (number(&spec[0]), number(&spec[1])) {
        (Some(r), Some(sigma)) if r > 0.0 && sigma > 0.0 => GaussianAxis {
          radius: kernel_half_width(r),
          sigma,
        },
        _ => return unevaluated(),
      }
    }
    other => match number(other) {
      Some(r) if r > 0.0 => gaussian_axis_from_radius(r),
      _ => return unevaluated(),
    },
  };
  if axis.radius == 0 || axis.sigma <= 0.0 {
    return unevaluated();
  }
  let (radius, sigma) = (axis.radius, axis.sigma);
  crate::evaluator::reserve_memory((2 * radius as u128 + 1).pow(2) * 8)?;
  let kernel_2d = || {
    let dyy = gaussian_derivative_values(radius, sigma, 2, 0);
    let dxx = gaussian_derivative_values(radius, sigma, 0, 2);
    dyy
      .iter()
      .zip(&dxx)
      .map(|(a, b)| a.iter().zip(b).map(|(p, q)| p + q).collect())
      .collect::<Vec<Vec<f64>>>()
  };

  match &args[0] {
    Expr::Image {
      width,
      height,
      channels,
      data,
      image_type,
      ..
    } => {
      let (w, h, ch) = (*width as usize, *height as usize, *channels as usize);
      let image_type = if *image_type == ImageType::Real64 {
        ImageType::Real64
      } else {
        ImageType::Real32
      };
      let mut out = vec![0.0; data.len()];
      if w > 0 && h > 0 {
        let kernel = kernel_2d();
        for c in 0..ch {
          let plane: Vec<f64> = (0..w * h).map(|i| data[i * ch + c]).collect();
          let filtered = convolve_plane_edge_padded(&plane, w, h, &kernel);
          for (i, v) in filtered.into_iter().enumerate() {
            out[i * ch + c] = v;
          }
        }
      }
      Ok(Expr::Image {
        color_space: None,
        display_size: None,
        width: *width,
        height: *height,
        channels: *channels,
        data: Arc::new(out),
        image_type,
      })
    }
    Expr::List(items) if !items.is_empty() => {
      let numbers =
        |row: &[Expr]| row.iter().map(&number).collect::<Option<Vec<f64>>>();
      let reals = |values: Vec<f64>| {
        Expr::List(values.into_iter().map(Expr::Real).collect())
      };
      // A vector.
      if let Some(values) = numbers(items) {
        let kernel = gaussian_second_derivative_kernel(radius, sigma);
        return Ok(reals(crate::functions::math_ast::convolve_edge_padded(
          &values, &kernel,
        )));
      }
      // A rectangular matrix.
      let rows: Option<Vec<Vec<f64>>> = items
        .iter()
        .map(|row| match row {
          Expr::List(r) => numbers(r),
          _ => None,
        })
        .collect();
      let Some(rows) = rows else {
        return unevaluated();
      };
      let w = rows[0].len();
      if w == 0 || rows.iter().any(|r| r.len() != w) {
        return unevaluated();
      }
      let h = rows.len();
      let plane: Vec<f64> = rows.into_iter().flatten().collect();
      let filtered = convolve_plane_edge_padded(&plane, w, h, &kernel_2d());
      Ok(Expr::List(
        filtered.chunks(w).map(|row| reals(row.to_vec())).collect(),
      ))
    }
    _ => unevaluated(),
  }
}

/// Best-effort numeric extraction shared by GaussianMatrix's argument
/// parsing. Returns `None` for non-numeric expressions so the caller can
/// keep the call symbolic.
fn expr_to_f64_opt(e: &Expr) -> Option<f64> {
  match e {
    Expr::Integer(n) => Some(*n as f64),
    Expr::Real(r) => Some(*r),
    _ => None,
  }
}

fn symbolic_gaussian_matrix(args: &[Expr]) -> Expr {
  unevaluated("GaussianMatrix", args)
}

/// Colorize[matrix, opts] — colorize an integer-label matrix as an RGB
/// byte image. Background label 0 is black. With the default
/// `ColorFunction -> Automatic` every other label gets a distinct hue; with
/// an explicit `ColorFunction -> f`, `f` is applied to each label's place
/// in `[0, 1]`; `f` may be a function, a named `ColorData` gradient
/// string, or a color-function head such as `Hue`. Non-matrix /
/// non-image arguments emit `Colorize::invinput` and stay symbolic,
/// matching wolframscript.
/// ImagePeriodogram[image, n, d, w, m] — the squared magnitude of the
/// image's 2D discrete Fourier transform, as Mathematica computes it: per
/// channel `PeriodogramArray[data, n, d, w, m]` (Woxi's implementation,
/// with the arguments passed through), rotated so the zero frequency sits
/// at the `Alignment` position (by default the center,
/// `Floor[(m - 1)/2]`), then `Log10` of it plus `$MachineEpsilon`,
/// rescaled to [0, 1] by `ImageAdjust` and returned as a byte image.
pub fn image_periodogram_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let eval = |e: Expr| crate::evaluator::evaluate_expr_to_expr(&e);
  let positional = args
    .iter()
    .position(|a| matches!(a, Expr::Rule { .. } | Expr::RuleDelayed { .. }))
    .unwrap_or(args.len());
  let Expr::Image {
    width,
    height,
    channels,
    data,
    image_type,
    color_space,
    ..
  } = &args[0]
  else {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "ImagePeriodogram::imginv: Expecting an image or graphics instead of ",
      &args[0],
      ".",
    ));
    return Ok(unevaluated("ImagePeriodogram", args));
  };
  if !(1..=5).contains(&positional) {
    return Ok(unevaluated("ImagePeriodogram", args));
  }
  let (w, h) = (*width as usize, *height as usize);
  let mut ch = *channels as usize;
  // Transparency is dropped; a bit image is analyzed as gray levels.
  let color = if ch == 2 || ch == 4 { ch - 1 } else { ch };
  let _ = image_type;

  // The size of the transformed array along each axis: the padding length
  // `m` (5th argument), else the partition length `n` (2nd), else the
  // image's own size.
  let axis_lengths = |spec: Option<&Expr>, default: [usize; 2]| -> [usize; 2] {
    let len = |e: &Expr, d: usize| match e {
      Expr::Integer(k) if *k > 0 => *k as usize,
      _ => d,
    };
    match spec {
      Some(Expr::List(items)) if items.len() == 2 => {
        [len(&items[0], default[0]), len(&items[1], default[1])]
      }
      Some(e) => [len(e, default[0]), len(e, default[1])],
      None => default,
    }
  };
  let n = axis_lengths(args[..positional].get(1), [h, w]);
  let m = axis_lengths(args[..positional].get(4), n);
  let align = option_value(&args[positional..], "Alignment");
  let has = |side: &str| match align {
    Some(Expr::Identifier(s)) => s == side,
    Some(Expr::List(items)) => items
      .iter()
      .any(|i| matches!(i, Expr::Identifier(s) if s == side)),
    _ => false,
  };
  let shift_y = if has("Top") {
    0
  } else if has("Bottom") {
    m[0] - 1
  } else {
    (m[0] - 1) / 2
  };
  let shift_x = if has("Left") {
    0
  } else if has("Right") {
    m[1] - 1
  } else {
    (m[1] - 1) / 2
  };

  let mut planes: Vec<Vec<f64>> = Vec::with_capacity(color);
  let (mut out_h, mut out_w) = (0usize, 0usize);
  for c in 0..color {
    let matrix = Expr::List(
      (0..h)
        .map(|y| {
          Expr::List(
            (0..w)
              .map(|x| Expr::Real(data[(y * w + x) * ch + c]))
              .collect(),
          )
        })
        .collect(),
    );
    let mut pa_args = vec![matrix];
    pa_args.extend(args[1..positional].iter().cloned());
    let pa = eval(call("PeriodogramArray", pa_args))?;
    let Expr::List(rows) = &pa else {
      return Ok(unevaluated("ImagePeriodogram", args));
    };
    let ph = rows.len();
    let pw = match rows.first() {
      Some(Expr::List(r)) => r.len(),
      _ => 0,
    };
    if ph == 0 || pw == 0 {
      return Ok(unevaluated("ImagePeriodogram", args));
    }
    let mut plane = vec![0.0; ph * pw];
    for (y, row) in rows.iter().enumerate() {
      let Expr::List(cells) = row else {
        return Ok(unevaluated("ImagePeriodogram", args));
      };
      for (x, v) in cells.iter().enumerate() {
        let Some(v) = crate::functions::math_ast::try_eval_to_f64(v) else {
          return Ok(unevaluated("ImagePeriodogram", args));
        };
        // RotateRight by {shift_y, shift_x}.
        let (ty, tx) = ((y + shift_y) % ph, (x + shift_x) % pw);
        plane[ty * pw + tx] = (v + f64::EPSILON).log10();
      }
    }
    (out_h, out_w) = (ph, pw);
    planes.push(plane);
  }
  ch = color;
  let mut interleaved = vec![0.0; out_h * out_w * ch];
  for (c, plane) in planes.iter().enumerate() {
    for (i, v) in plane.iter().enumerate() {
      interleaved[i * ch + c] = *v as f32 as f64;
    }
  }
  let raw = Expr::Image {
    color_space: *color_space,
    display_size: None,
    width: out_w as u32,
    height: out_h as u32,
    channels: ch as u8,
    data: Arc::new(interleaved),
    image_type: ImageType::Real32,
  };
  let adjusted = image_adjust_ast(&[raw])?;
  eval(call("Image", vec![adjusted, Expr::String("Byte".into())]))
}

/// ReliefImage[data] / ReliefImage[image] — a shaded-relief rendering of a
/// height field, following Mathematica's implementation: the heights are
/// colored by `ColorFunction` (default `"DarkTerrain"`) after rescaling to
/// [0, 1], and each color is multiplied by the diffuse lighting of the cell
/// to its lower right: with `A`, `B` the 2×2 finite differences of the
/// heights, tiles of `lx = depth/(0.15 w)` by `ly = depth/(0.15 h)` and
/// light direction `L` (`LightingAngle`, default azimuth 3π/4 and
/// elevation π/4), the intensity is
/// `contrast (n·L/|n| + 1)/2 + brightness` for `n = {A ly, B lx, lx ly}`
/// (`Method -> {"Contrast" -> 1.2, "Brightness" -> 0}`). The last row and
/// column reuse the intensity of their neighbor. The result is a byte RGB
/// image; a color image is averaged over its channels first.
pub fn relief_image_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let invalid = || {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "ReliefImage::input: Argument ",
      &args[0],
      " at position 1 is not a 2 x 2 or larger numerical matrix of real values.",
    ));
    Ok(unevaluated("ReliefImage", args))
  };
  let (h, w, heights): (usize, usize, Vec<f64>) = match &args[0] {
    Expr::Image {
      width,
      height,
      channels,
      data,
      ..
    } => {
      let ch = (*channels as usize).max(1);
      // An alpha channel does not take part in the gray level.
      let color = if ch == 2 || ch == 4 { ch - 1 } else { ch };
      let vals = data
        .chunks(ch)
        .map(|px| px[..color].iter().sum::<f64>() / color as f64)
        .collect();
      (*height as usize, *width as usize, vals)
    }
    Expr::List(rows) => {
      let mut vals = Vec::new();
      let mut w = 0;
      for (i, row) in rows.iter().enumerate() {
        let Expr::List(cells) = row else {
          return invalid();
        };
        if i == 0 {
          w = cells.len();
        } else if cells.len() != w {
          return invalid();
        }
        for c in cells {
          match crate::functions::math_ast::try_eval_to_f64(c) {
            Some(v) if v.is_finite() => vals.push(v),
            _ => return invalid(),
          }
        }
      }
      (rows.len(), w, vals)
    }
    _ => return invalid(),
  };
  if h < 2 || w < 2 {
    return invalid();
  }

  let opts = &args[1..];
  // The light direction, or None for flat (unlit) coloring.
  let light = {
    let side = |e: &Expr| match e {
      Expr::Identifier(s) => match s.as_str() {
        "Right" => Some(0.0),
        "Top" => Some(std::f64::consts::FRAC_PI_2),
        "Left" => Some(std::f64::consts::PI),
        "Bottom" => Some(3.0 * std::f64::consts::FRAC_PI_2),
        _ => None,
      },
      other => crate::functions::math_ast::try_eval_to_f64(other),
    };
    let default_elevation = std::f64::consts::FRAC_PI_4;
    let angles = match option_value(opts, "LightingAngle") {
      None => Some((3.0 * std::f64::consts::FRAC_PI_4, default_elevation)),
      Some(Expr::Identifier(s)) if s == "Automatic" => {
        Some((3.0 * std::f64::consts::FRAC_PI_4, default_elevation))
      }
      Some(Expr::Identifier(s)) if s == "None" => None,
      Some(Expr::List(pair)) if pair.len() == 2 => {
        match (side(&pair[0]), side(&pair[1])) {
          (Some(a), Some(e)) => Some((a, e)),
          _ => return Ok(unevaluated("ReliefImage", args)),
        }
      }
      Some(other) => match side(other) {
        Some(a) => Some((a, default_elevation)),
        None => return Ok(unevaluated("ReliefImage", args)),
      },
    };
    angles.map(|(az, el): (f64, f64)| {
      [el.cos() * az.cos(), el.cos() * az.sin(), el.sin()]
    })
  };
  let (mut contrast, mut brightness) = (1.2, 0.0);
  if let Some(Expr::List(method)) = option_value(opts, "Method") {
    let method_value = |key: &str| {
      method.iter().find_map(|o| match o {
        Expr::Rule {
          pattern,
          replacement,
        } if matches!(pattern.as_ref(), Expr::String(k) if k == key) => {
          crate::functions::math_ast::try_eval_to_f64(replacement)
        }
        _ => None,
      })
    };
    contrast = method_value("Contrast").unwrap_or(contrast);
    brightness = method_value("Brightness").unwrap_or(brightness);
  }
  let color_function = option_value(opts, "ColorFunction")
    .filter(|f| !matches!(f, Expr::Identifier(n) if n == "Automatic"));
  let scaling = option_value(opts, "ColorFunctionScaling")
    .is_none_or(crate::functions::plot::color_function_scaling_on);

  // The z range: PlotRange -> All, widened by 1/2 each way when flat.
  let (mut lo, mut hi) = heights
    .iter()
    .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &v| {
      (lo.min(v), hi.max(v))
    });
  if hi - lo == 0.0 {
    lo -= 0.5;
    hi += 0.5;
  }
  let depth = hi - lo;

  let mut intensity = vec![1.0_f64; h * w];
  if let Some([sx, sy, sz]) = light {
    let lx = depth / 0.15 / w as f64;
    let ly = depth / 0.15 / h as f64;
    let at = |y: usize, x: usize| heights[y * w + x];
    for y in 0..h {
      for x in 0..w {
        let (y0, x0) = (y.min(h - 2), x.min(w - 2));
        let (a, b, c, d) = (
          at(y0, x0),
          at(y0, x0 + 1),
          at(y0 + 1, x0),
          at(y0 + 1, x0 + 1),
        );
        let gx = 0.5 * (a - b + c - d);
        let gy = 0.5 * (a + b - c - d);
        let dot = gx * ly * sx + gy * lx * sy + lx * ly * sz;
        let norm = (ly * ly * gx * gx + lx * lx * gy * gy + lx * lx * ly * ly)
          .sqrt()
          + f64::EPSILON;
        intensity[y * w + x] =
          contrast * f64::midpoint(dot / norm, 1.0) + brightness;
      }
    }
  }

  let mut data = Vec::with_capacity(h * w * 3);
  for (i, &v) in heights.iter().enumerate() {
    let t = if scaling { (v - lo) / depth } else { v };
    let (r, g, b) = match color_function {
      None => crate::functions::chart::sample_named_gradient("DarkTerrain", t)
        .unwrap_or((t, t, t)),
      Some(Expr::String(name)) => {
        match crate::functions::chart::sample_named_gradient(name, t) {
          Some(c) => c,
          None => return Ok(unevaluated("ReliefImage", args)),
        }
      }
      Some(f) => {
        let value =
          crate::evaluator::evaluate_expr_to_expr(&Expr::CurriedCall {
            func: Box::new(f.clone()),
            args: vec![Expr::Real(t)],
          })?;
        match crate::functions::graphics::parse_color_function_result(&value) {
          Some(c) => (c.r, c.g, c.b),
          None => return Ok(unevaluated("ReliefImage", args)),
        }
      }
    };
    let k = intensity[i];
    for c in [r, g, b] {
      data.push(((c * k).clamp(0.0, 1.0) * 255.0).round() / 255.0);
    }
  }
  Ok(Expr::Image {
    color_space: Some("RGB"),
    display_size: None,
    width: w as u32,
    height: h as u32,
    channels: 3,
    data: Arc::new(data),
    image_type: ImageType::Byte,
  })
}

/// The labels of a rectangular integer matrix (rank 2) or integer array
/// of rank 3, in row-major order, with the array's dimensions.
fn integer_label_array(e: &Expr) -> Option<(Vec<usize>, Vec<i64>)> {
  fn collect(
    e: &Expr,
    depth: usize,
    dims: &mut Vec<usize>,
    out: &mut Vec<i64>,
  ) -> Option<()> {
    match e {
      Expr::Integer(n) if depth == dims.len() => {
        out.push(i64::try_from(*n).ok()?);
        Some(())
      }
      Expr::List(items) if depth < dims.len() => {
        if dims[depth] == 0 {
          dims[depth] = items.len();
        }
        if items.is_empty() || items.len() != dims[depth] {
          return None;
        }
        items
          .iter()
          .try_for_each(|i| collect(i, depth + 1, dims, out))
      }
      _ => None,
    }
  }
  for rank in [2usize, 3] {
    let mut dims = vec![0; rank];
    let mut labels = Vec::new();
    if collect(e, 0, &mut dims, &mut labels).is_some() {
      return Some((dims, labels));
    }
  }
  None
}

pub fn colorize_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if let Some((dims, labels)) = integer_label_array(&args[0]) {
    let max = labels.iter().copied().max().unwrap_or(0).max(1) as f64;
    let color_function = option_value(&args[1..], "ColorFunction")
      .filter(|f| !matches!(f, Expr::Identifier(n) if n == "Automatic"));
    // Each distinct label is colored once and reused for every pixel. Label
    // k of m takes the color at the middle (k - 1/2)/m of its share of
    // [0, 1]; label 0 is the black background. The result is a byte image
    // whose channel value v falls in byte ceil(256 v) - 1, the way
    // wolframscript quantizes it (0.125 is byte 31, 0.9 byte 230).
    let mut palette: std::collections::HashMap<i64, (f64, f64, f64)> =
      std::collections::HashMap::new();
    let mut data: Vec<f64> = Vec::with_capacity(labels.len() * 3);
    let to_byte = |c: f64| {
      if c <= 0.0 {
        0.0
      } else {
        ((c * 256.0).ceil() - 1.0).clamp(0.0, 255.0) / 255.0
      }
    };
    for v in &labels {
      let (r, g, b) = *palette.entry(*v).or_insert_with(|| {
        if *v == 0 {
          return (0.0, 0.0, 0.0);
        }
        let t = (*v as f64 - 0.5) / max;
        let (r, g, b) = colorize_label(*v, t, color_function);
        (to_byte(r), to_byte(g), to_byte(b))
      });
      data.extend([r, g, b]);
    }
    // A rank-3 label array colors into an RGB byte volume.
    if let [depth, rows, columns] = dims[..] {
      let levels: Vec<f64> = data.iter().map(|v| (v * 255.0).round()).collect();
      return Ok(integer_voxels(image3d_from_channels(
        [depth, rows, columns],
        3,
        &levels,
        vec![
          Expr::String("Byte".into()),
          rule_expr(id_expr("ColorSpace"), Expr::String("RGB".into())),
          rule_expr(id_expr("Interleaving"), id_expr("True")),
        ],
      )));
    }
    return Ok(Expr::Image {
      color_space: None,
      display_size: None,
      width: dims[1] as u32,
      height: dims[0] as u32,
      channels: 3,
      data: Arc::new(data),
      image_type: ImageType::Byte,
    });
  }
  // An image is colored through a lookup table, the way wolframscript
  // does it: a color image is taken to grayscale, values are clipped to
  // [0, 1], and a pixel x takes the table entry i = min(floor(1024 x),
  // 1023) (for an integer image type its raw integer value). The table
  // runs up to imax, the largest entry used, and is filled in full, after
  // probing the function at 0, 1/2 and 1 twice; entry i is the
  // `ColorFunction` at i/imax (i/1023 with `ColorFunctionScaling ->
  // False`). The result is an RGB byte image.
  if let Expr::Image {
    channels,
    image_type,
    ..
  } = &args[0]
    && let Some(cf) = option_value(&args[1..], "ColorFunction")
      .filter(|f| !matches!(f, Expr::Identifier(n) if n == "Automatic"))
  {
    let gray = if *channels == 1 {
      args[0].clone()
    } else {
      crate::evaluator::evaluate_expr_to_expr(&call(
        "ColorConvert",
        vec![args[0].clone(), Expr::String("Grayscale".into())],
      ))?
    };
    let Expr::Image {
      width,
      height,
      channels: 1,
      data,
      ..
    } = &gray
    else {
      return Ok(unevaluated("Colorize", args));
    };
    let scaled = option_value(&args[1..], "ColorFunctionScaling")
      .is_none_or(crate::functions::plot::color_function_scaling_on);
    let integer_range = match image_type {
      ImageType::Bit => Some(1.0),
      ImageType::Byte => Some(255.0),
      ImageType::Bit16 => Some(65535.0),
      _ => None,
    };
    let index = |v: f64| match integer_range {
      Some(range) => (v.clamp(0.0, 1.0) * range).round() as usize,
      None => ((v.clamp(0.0, 1.0) * 1024.0).floor() as usize).min(1023),
    };
    let imax = data.iter().map(|&v| index(v)).max().unwrap_or(0);
    let to_byte = |c: f64| {
      if c <= 0.0 {
        0.0
      } else {
        ((c * 256.0).ceil() - 1.0).clamp(0.0, 255.0) / 255.0
      }
    };
    for _ in 0..2 {
      for t in [0.0, 0.5, 1.0] {
        colorize_label(0, t, Some(cf));
      }
    }
    let table: Vec<(f64, f64, f64)> = (0..=imax)
      .map(|i| {
        let t = if !scaled {
          i as f64 * (1.0 / 1023.0)
        } else if imax == 0 {
          0.0
        } else {
          i as f64 * (1.0 / imax as f64)
        };
        let (r, g, b) = colorize_label(0, t, Some(cf));
        (to_byte(r), to_byte(g), to_byte(b))
      })
      .collect();
    let mut out: Vec<f64> = Vec::with_capacity(data.len() * 3);
    for &v in data.iter() {
      let (r, g, b) = table[index(v)];
      out.extend([r, g, b]);
    }
    return Ok(Expr::Image {
      color_space: Some("RGB"),
      display_size: None,
      width: *width,
      height: *height,
      channels: 3,
      data: Arc::new(out),
      image_type: ImageType::Byte,
    });
  }
  let is_image = matches!(&args[0], Expr::Image { .. });
  if !is_image {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "Colorize::invinput: Expecting an integer matrix or an image instead of ",
      &args[0],
      ".",
    ));
  }
  Ok(unevaluated("Colorize", args))
}

/// The RGB color of one `Colorize` label. `t` is the label rescaled to
/// `[0, 1]`; `color_function` is `None` for the automatic palette.
fn colorize_label(
  label: i64,
  t: f64,
  color_function: Option<&Expr>,
) -> (f64, f64, f64) {
  let Some(f) = color_function else {
    // Golden-ratio hue steps keep neighboring labels visually distinct.
    let hue = (label as f64 * 0.618_033_988_749_895).rem_euclid(1.0);
    return hsv_to_rgb(hue, 0.6, 0.9);
  };
  let color = match f {
    Expr::String(scheme) => {
      crate::functions::chart::sample_named_gradient(scheme, t)
        .map(|(r, g, b)| {
          call(
            "RGBColor",
            vec![Expr::Real(r), Expr::Real(g), Expr::Real(b)],
          )
        })
        .or_else(|| {
          let scheme_fn = crate::evaluator::evaluate_expr_to_expr(&call(
            "ColorData",
            vec![f.clone()],
          ))
          .ok()?;
          crate::evaluator::apply_function_to_arg(&scheme_fn, &Expr::Real(t))
            .ok()
        })
    }
    Expr::Identifier(head) => {
      crate::evaluator::evaluate_expr_to_expr(&call(head, vec![Expr::Real(t)]))
        .ok()
    }
    other => {
      crate::evaluator::apply_function_to_arg(other, &Expr::Real(t)).ok()
    }
  };
  color
    .and_then(|c| color_directive_to_rgb(&c))
    .map_or((t, t, t), |(r, g, b, _)| (r, g, b))
}

/// The positions of the 8-connected foreground neighbors of pixel `i`.
/// Everything beyond the border counts as background.
fn neighbors_of(
  alive: &[bool],
  w: usize,
  h: usize,
  i: usize,
) -> Vec<(usize, usize)> {
  let (y, x) = (i / w, i % w);
  let mut out = Vec::with_capacity(8);
  for dy in -1i64..=1 {
    for dx in -1i64..=1 {
      if dy == 0 && dx == 0 {
        continue;
      }
      let ny = y as i64 + dy;
      let nx = x as i64 + dx;
      if ny < 0 || nx < 0 || ny >= h as i64 || nx >= w as i64 {
        continue;
      }
      if alive[ny as usize * w + nx as usize] {
        out.push((ny as usize, nx as usize));
      }
    }
  }
  out
}

/// Whether pixel `i` is the tip of a branch: its foreground neighbors form
/// a single 8-connected clump, and at most one of them is edge-adjacent.
///
/// The clump condition is what makes the end of a diagonal staircase a tip
/// even though it has two neighbors; the 4-neighbor cap is what stops the
/// corner of a solid block — whose three neighbors are also one clump —
/// from counting as one. A pixel with no neighbors at all is an isolated
/// point rather than a tip, and survives.
fn is_branch_tip(alive: &[bool], w: usize, h: usize, i: usize) -> bool {
  if !alive[i] {
    return false;
  }
  let neighbors = neighbors_of(alive, w, h, i);
  if neighbors.is_empty() {
    return false;
  }
  let (y, x) = (i / w, i % w);
  let edge_adjacent = neighbors
    .iter()
    .filter(|(ny, nx)| ny.abs_diff(y) + nx.abs_diff(x) == 1)
    .count();
  if edge_adjacent > 1 {
    return false;
  }
  // One clump: grow from the first neighbor through 8-adjacency.
  let mut seen = vec![false; neighbors.len()];
  seen[0] = true;
  let mut stack = vec![0usize];
  let mut reached = 1;
  while let Some(a) = stack.pop() {
    for b in 0..neighbors.len() {
      if seen[b] {
        continue;
      }
      if neighbors[a].0.abs_diff(neighbors[b].0) <= 1
        && neighbors[a].1.abs_diff(neighbors[b].1) <= 1
      {
        seen[b] = true;
        reached += 1;
        stack.push(b);
      }
    }
  }
  reached == neighbors.len()
}

/// The number of connected components of the `true` pixels of a mask, with
/// 8-connectivity when `corners` is set and 4-connectivity otherwise.
fn count_components(mask: &[bool], w: usize, h: usize, corners: bool) -> usize {
  let mut seen = vec![false; w * h];
  let mut stack: Vec<usize> = Vec::new();
  let mut count = 0;
  for start in 0..w * h {
    if !mask[start] || seen[start] {
      continue;
    }
    count += 1;
    seen[start] = true;
    stack.push(start);
    while let Some(i) = stack.pop() {
      let (y, x) = ((i / w) as i64, (i % w) as i64);
      for dy in -1i64..=1 {
        for dx in -1i64..=1 {
          if (dy == 0 && dx == 0) || (!corners && dy != 0 && dx != 0) {
            continue;
          }
          let (ny, nx) = (y + dy, x + dx);
          if ny < 0 || nx < 0 || ny >= h as i64 || nx >= w as i64 {
            continue;
          }
          let j = ny as usize * w + nx as usize;
          if mask[j] && !seen[j] {
            seen[j] = true;
            stack.push(j);
          }
        }
      }
    }
  }
  count
}

/// MorphologicalEulerNumber[image] / MorphologicalEulerNumber[image, t] —
/// the number of foreground components minus the number of holes in them.
/// Pixels above the threshold `t` (default 0; a color pixel by its gray
/// level) are foreground. With `CornerNeighbors -> True` (the default)
/// foreground pixels connect through corners and holes do not, and the
/// other way round with `False`. `Padding` (default 0) is the value assumed
/// outside the image: a foreground padding encloses every background
/// region touching the border.
pub fn morphological_euler_number_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let Expr::Image {
    width,
    height,
    channels,
    data,
    ..
  } = &args[0]
  else {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "MorphologicalEulerNumber::imginv: Expecting an image or graphics instead of ",
      &args[0],
      ".",
    ));
    return Ok(unevaluated("MorphologicalEulerNumber", args));
  };
  let positional = args
    .iter()
    .position(|a| matches!(a, Expr::Rule { .. } | Expr::RuleDelayed { .. }))
    .unwrap_or(args.len());
  if positional > 2 {
    return Ok(unevaluated("MorphologicalEulerNumber", args));
  }
  let threshold = match args[..positional].get(1) {
    None => 0.0,
    Some(t) => {
      if let Some(v) = crate::functions::math_ast::try_eval_to_f64(t) {
        v
      } else {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "MorphologicalEulerNumber::rthres: The specified threshold value ",
          t,
          " should represent a real number.",
        ));
        return Ok(unevaluated("MorphologicalEulerNumber", args));
      }
    }
  };
  let opts = &args[positional..];
  let corners = !matches!(
    option_value(opts, "CornerNeighbors"),
    Some(Expr::Identifier(v)) if v == "False"
  );
  let pad_value = match option_value(opts, "Padding") {
    None => 0.0,
    Some(v) => match crate::functions::math_ast::try_eval_to_f64(v) {
      Some(p) => p,
      None => return Ok(unevaluated("MorphologicalEulerNumber", args)),
    },
  };
  let (w, h, ch) = (*width as usize, *height as usize, *channels as usize);
  let gray = |px: &[f64]| match px.len() {
    0 => 0.0,
    1 | 2 => px[0],
    _ => 0.299 * px[0] + 0.587 * px[1] + 0.114 * px[2],
  };
  // The image inside a one-pixel frame of padding.
  let (pw, ph) = (w + 2, h + 2);
  let pad_fg = pad_value > threshold;
  let mut mask = vec![pad_fg; pw * ph];
  for y in 0..h {
    for x in 0..w {
      let i = (y * w + x) * ch;
      mask[(y + 1) * pw + x + 1] = gray(&data[i..i + ch]) > threshold;
    }
  }
  let background: Vec<bool> = mask.iter().map(|m| !m).collect();
  let objects = count_components(&mask, pw, ph, corners) as i64;
  let gaps = count_components(&background, pw, ph, !corners) as i64;
  // A background frame is one region that surrounds everything, not a hole.
  let holes = if pad_fg { gaps } else { gaps - 1 };
  Ok(Expr::Integer((objects - holes) as i128))
}

/// Label the 8-connected components of a foreground mask. The result has
/// one entry per pixel: `Some(label)` for a foreground pixel, `None` for a
/// background one. Labels are numbered from 0 in raster order of their
/// first pixel.
fn connected_components(
  alive: &[bool],
  w: usize,
  h: usize,
) -> Vec<Option<usize>> {
  let mut labels: Vec<Option<usize>> = vec![None; w * h];
  let mut next = 0usize;
  let mut stack: Vec<(usize, usize)> = Vec::new();
  for start in 0..w * h {
    if !alive[start] || labels[start].is_some() {
      continue;
    }
    let label = next;
    next += 1;
    labels[start] = Some(label);
    stack.push((start / w, start % w));
    while let Some((y, x)) = stack.pop() {
      for dy in -1i64..=1 {
        for dx in -1i64..=1 {
          let ny = y as i64 + dy;
          let nx = x as i64 + dx;
          if ny < 0 || nx < 0 || ny >= h as i64 || nx >= w as i64 {
            continue;
          }
          let i = ny as usize * w + nx as usize;
          if alive[i] && labels[i].is_none() {
            labels[i] = Some(label);
            stack.push((ny as usize, nx as usize));
          }
        }
      }
    }
  }
  labels
}

/// Pruning[img] / Pruning[img, n] — remove the outermost branches of the
/// thin objects in an image by setting their pixels to black.
///
/// One pass deletes every *endpoint*: a foreground pixel whose 8-connected
/// foreground neighbors are either a single pixel or two pixels that touch
/// each other (the tip of a staircase). A pixel with three or more
/// neighbors is a *branch point*.
///
/// `Pruning[img, n]` runs `n` such passes — `Infinity` runs them until
/// nothing more falls away — and prunes only the connected components that
/// contain a branch point, so a component that is one unbranched arc is a
/// shape rather than a branch and is left whole however long the pass count
/// is.
///
/// `Pruning[img]` is a different operation, not `n = 1`: it erodes from
/// both ends without that protection, so every thin arc is worn down to a
/// single pixel. wolframscript draws the same distinction between the two
/// forms.
///
/// A pixel with no foreground neighbor at all is an isolated point, not a
/// branch tip, and survives. Surviving pixels keep their original value,
/// so grayscale detail is preserved and only the pruned pixels go to 0;
/// each channel of a multichannel image is pruned on its own. Pixels
/// beyond the border count as background (`Padding -> 0`, the default).
pub fn pruning_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unevaluated = || unevaluated("Pruning", args);
  let Expr::Image {
    color_space,
    display_size: _,
    width,
    height,
    channels,
    data,
    image_type,
  } = &args[0]
  else {
    reject_label_image("Pruning", &args[0]);
    return Ok(unevaluated());
  };
  if args.len() > 2 {
    return Ok(unevaluated());
  }
  // The branch-length limit: a non-negative integer, or Infinity for
  // "until stable". Anything else is reported as `invniter` and left
  // unevaluated. With no limit given at all every arc is worn down to a
  // point, which is a different operation — see the doc comment.
  let passes: usize = match args.get(1) {
    None => usize::MAX,
    Some(Expr::Identifier(name)) if name == "Infinity" => usize::MAX,
    Some(Expr::Integer(n)) if *n >= 0 => *n as usize,
    Some(_) => {
      crate::emit_message(
        "Pruning::invniter: Expecting a non-negative integer value for the \
         number of iterations.",
      );
      return Ok(unevaluated());
    }
  };
  // Only the explicit-count form protects unbranched components; the bare
  // `Pruning[img]` wears every arc down to a single pixel.
  let protect_unbranched = args.len() > 1;

  let w = *width as usize;
  let h = *height as usize;
  let ch = *channels as usize;
  if w == 0 || h == 0 || ch == 0 || passes == 0 {
    return Ok(args[0].clone());
  }
  let mut new_data = data.as_ref().clone();
  for c_idx in 0..ch {
    // `alive[y * w + x]` tracks whether the pixel is still foreground.
    let mut alive: Vec<bool> = (0..w * h)
      .map(|i| new_data[i * ch + c_idx] != 0.0)
      .collect();
    // `Pruning[img, n]` only touches components that had a branch point to
    // begin with: a component that is one unbranched arc is a shape, not a
    // branch, and survives however many passes are asked for. The bare
    // `Pruning[img]` has no such protection.
    let prunable: Vec<bool> = if protect_unbranched {
      let labels = connected_components(&alive, w, h);
      let count = labels.iter().flatten().max().map_or(0, |l| l + 1);
      let mut branched = vec![false; count];
      for i in 0..w * h {
        if let Some(label) = labels[i]
          && neighbors_of(&alive, w, h, i).len() >= 3
        {
          branched[label] = true;
        }
      }
      (0..w * h)
        .map(|i| labels[i].is_some_and(|label| branched[label]))
        .collect()
    } else {
      vec![true; w * h]
    };

    for _ in 0..passes {
      let labels = connected_components(&alive, w, h);
      let component_count = labels.iter().flatten().max().map_or(0, |l| l + 1);
      let doomed_mask: Vec<bool> = (0..w * h)
        .map(|i| prunable[i] && is_branch_tip(&alive, w, h, i))
        .collect();
      let mut doomed: Vec<usize> =
        (0..w * h).filter(|&i| doomed_mask[i]).collect();

      // A component all of whose pixels are tips would vanish altogether.
      // `Pruning[img, n]` leaves such a component alone for good; the bare
      // form keeps its first pixel, so a thin arc wears down to a single
      // point rather than to nothing.
      let mut all_tips = vec![true; component_count];
      for i in 0..w * h {
        if let Some(label) = labels[i]
          && !doomed_mask[i]
        {
          all_tips[label] = false;
        }
      }
      let mut spared = vec![false; component_count];
      doomed.retain(|&i| {
        let Some(label) = labels[i] else { return true };
        if !all_tips[label] {
          return true;
        }
        if protect_unbranched {
          return false; // the whole component stays
        }
        if spared[label] {
          return true;
        }
        spared[label] = true;
        false
      });

      if doomed.is_empty() {
        break; // stable; further passes would change nothing
      }
      for &i in &doomed {
        alive[i] = false;
        new_data[i * ch + c_idx] = 0.0;
      }
    }
  }
  Ok(Expr::Image {
    color_space: *color_space,
    display_size: None,
    width: *width,
    height: *height,
    channels: *channels,
    data: Arc::new(new_data),
    image_type: *image_type,
  })
}

/// The pixels of an image as a gray plane `(width, height, values)` in
/// raster order (top row first); `None` for anything that is not an image.
fn image_gray_plane(e: &Expr) -> Option<(usize, usize, Vec<f64>)> {
  let rows = image_gray_matrix(e)?;
  let h = rows.len();
  let w = rows.first().map_or(0, Vec::len);
  Some((w, h, rows.into_iter().flatten().collect()))
}

/// The pixels around `(y, x)`, clockwise from the one above:
/// N, NE, E, SE, S, SW, W, NW. Anything beyond the border is `false`.
fn pixel_ring(
  mask: &[bool],
  w: usize,
  h: usize,
  y: usize,
  x: usize,
) -> [bool; 8] {
  const OFFSETS: [(i64, i64); 8] = [
    (-1, 0),
    (-1, 1),
    (0, 1),
    (1, 1),
    (1, 0),
    (1, -1),
    (0, -1),
    (-1, -1),
  ];
  let mut ring = [false; 8];
  for (slot, (dy, dx)) in ring.iter_mut().zip(OFFSETS) {
    let ny = y as i64 + dy;
    let nx = x as i64 + dx;
    if ny >= 0 && nx >= 0 && ny < h as i64 && nx < w as i64 {
      *slot = mask[ny as usize * w + nx as usize];
    }
  }
  ring
}

/// How many separate runs of set pixels the ring contains.
fn ring_runs(ring: [bool; 8]) -> usize {
  (0..8).filter(|&i| !ring[i] && ring[(i + 1) % 8]).count()
}

/// Reduce a foreground mask to a one-pixel-wide skeleton (Zhang–Suen
/// thinning). Isolated pixels and the tips of thin lines survive.
fn thin_to_skeleton(fg: &mut [bool], w: usize, h: usize) {
  loop {
    let mut changed = false;
    for second_pass in [false, true] {
      let mut doomed = Vec::new();
      for y in 0..h {
        for x in 0..w {
          if !fg[y * w + x] {
            continue;
          }
          let ring = pixel_ring(fg, w, h, y, x);
          let neighbors = ring.iter().filter(|&&p| p).count();
          if !(2..=6).contains(&neighbors) || ring_runs(ring) != 1 {
            continue;
          }
          let (n, e, s, west) = (ring[0], ring[2], ring[4], ring[6]);
          let keep = if second_pass {
            n && west && (e || s)
          } else {
            e && s && (n || west)
          };
          if !keep {
            doomed.push(y * w + x);
          }
        }
      }
      changed |= !doomed.is_empty();
      for i in doomed {
        fg[i] = false;
      }
    }
    if !changed {
      break;
    }
  }
}

/// Thin a foreground mask the way `Thinning` does by default: the
/// two-subiteration parallel algorithm of Lam, Lee and Suen (1992), with
/// everything beyond the border background (`Padding -> 0`). With the
/// neighbors x1…x8 counterclockwise from the east, a pixel is deleted
/// when its crossing number is 1, min(n1, n2) is 2 or 3, and — in the first
/// subiteration — (x2 ∨ x3 ∨ ¬x8) ∧ x1 is false, or — in the second —
/// (x6 ∨ x7 ∨ ¬x4) ∧ x5 is false.
fn lam_lee_suen_thinning(fg: &mut [bool], w: usize, h: usize) {
  // Clockwise ring from `pixel_ring` (N, NE, E, SE, S, SW, W, NW) turned
  // into x1…x8 (E, NE, N, NW, W, SW, S, SE).
  const FROM_RING: [usize; 8] = [2, 1, 0, 7, 6, 5, 4, 3];
  loop {
    let mut changed = false;
    for second in [false, true] {
      let mut doomed = Vec::new();
      for y in 0..h {
        for x in 0..w {
          if !fg[y * w + x] {
            continue;
          }
          let ring = pixel_ring(fg, w, h, y, x);
          let n: [bool; 8] = FROM_RING.map(|i| ring[i]);
          // x(i) for i = 1…8, wrapping around.
          let xi = |i: usize| n[(i - 1) % 8];
          let crossing = (1..=4)
            .filter(|&i| !xi(2 * i - 1) && (xi(2 * i) || xi(2 * i + 1)))
            .count();
          let n1 = (1..=4).filter(|&k| xi(2 * k - 1) || xi(2 * k)).count();
          let n2 = (1..=4).filter(|&k| xi(2 * k) || xi(2 * k + 1)).count();
          if crossing != 1 || !(2..=3).contains(&n1.min(n2)) {
            continue;
          }
          let protected = if second {
            (xi(6) || xi(7) || !xi(4)) && xi(5)
          } else {
            (xi(2) || xi(3) || !xi(8)) && xi(1)
          };
          if !protected {
            doomed.push(y * w + x);
          }
        }
      }
      changed |= !doomed.is_empty();
      for i in doomed {
        fg[i] = false;
      }
    }
    if !changed {
      break;
    }
  }
}

/// Thinning[image] — the one-pixel-wide skeleton of the foreground (pixels
/// above 1/2) of a binary image, as an image of the same type.
pub fn thinning_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let (Some((w, h, gray)), Expr::Image { image_type, .. }) =
    (image_gray_plane(&args[0]), &args[0])
  else {
    reject_label_image("Thinning", &args[0]);
    return Ok(unevaluated("Thinning", args));
  };
  let mut fg: Vec<bool> = gray.iter().map(|&v| v > 0.5).collect();
  lam_lee_suen_thinning(&mut fg, w, h);
  Ok(Expr::Image {
    color_space: None,
    display_size: None,
    width: w as u32,
    height: h as u32,
    channels: 1,
    data: Arc::new(fg.iter().map(|&b| if b { 1.0 } else { 0.0 }).collect()),
    image_type: *image_type,
  })
}

/// A key that orders `f64`s the way `f64::total_cmp` does.
fn total_order_key(v: f64) -> u64 {
  let bits = v.to_bits();
  if bits >> 63 == 1 {
    !bits
  } else {
    bits | (1 << 63)
  }
}

/// WatershedComponents[image] / WatershedComponents[image, markers] —
/// flood the image as a height field from its markers and label every
/// pixel with the number of the basin it drains into.
///
/// Without markers, each regional minimum (a connected plateau with no
/// lower neighbor) seeds a basin; the basins are numbered from 1 in raster
/// order of their first pixel. Explicit markers are a matrix of integers
/// the size of the image, where 0 means "not a marker". Pixels reached by
/// two different basins at once form the watershed lines and are labeled 0.
/// Pixels touch their eight neighbors.
pub fn watershed_components_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let unevaluated = || unevaluated("WatershedComponents", args);
  if args.is_empty() || args.len() > 2 {
    return Ok(unevaluated());
  }
  let Some((w, h, gray)) = image_gray_plane(&args[0]) else {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "WatershedComponents::imgvinv: Expecting an image, graphics or video \
       instead of ",
      &args[0],
      ".",
    ));
    return Ok(unevaluated());
  };
  let n = w * h;
  // `labels`: 0 = unlabeled, -1 = watershed line, otherwise the basin.
  let mut labels = vec![0i64; n];
  if let Some(markers) = args.get(1) {
    // Markers: an image of the same size (its nonzero pixels) or a list of
    // `{x, y}` pixel positions (y counted from the bottom). Each connected
    // group of marked pixels seeds one basin, numbered in reading order.
    let mut marked = vec![false; n];
    let positions: Option<Vec<(f64, f64)>> = match markers {
      Expr::List(items) => items
        .iter()
        .map(|p| match p {
          Expr::List(xy) if xy.len() == 2 => Some((
            crate::functions::math_ast::try_eval_to_f64(&xy[0])?,
            crate::functions::math_ast::try_eval_to_f64(&xy[1])?,
          )),
          _ => None,
        })
        .collect(),
      _ => None,
    };
    if let Some(positions) = positions {
      for (x, y) in positions {
        let (col, row) = (x.round() as i64 - 1, h as i64 - y.round() as i64);
        if (0..w as i64).contains(&col) && (0..h as i64).contains(&row) {
          marked[row as usize * w + col as usize] = true;
        }
      }
    } else if let Some((mw, mh, plane)) = image_gray_plane(markers)
      && (mw, mh) == (w, h)
    {
      for (k, v) in plane.iter().enumerate() {
        marked[k] = *v != 0.0;
      }
    } else {
      crate::emit_message(&crate::syntax::format_message_pieces(&[
        crate::syntax::MessagePiece::Text(format!(
          "WatershedComponents::mkinv: Expecting either an image or graphics with dimensions {{{w}, {h}}} or a list of positions to specify markers instead of "
        )),
        crate::syntax::MessagePiece::Expr(markers),
        crate::syntax::MessagePiece::Text(".".to_string()),
      ]));
      return Ok(unevaluated());
    }
    let mut next = 0i64;
    for start in 0..n {
      if !marked[start] || labels[start] != 0 {
        continue;
      }
      next += 1;
      labels[start] = next;
      let mut stack = vec![start];
      while let Some(p) = stack.pop() {
        let (y, x) = ((p / w) as i64, (p % w) as i64);
        for dy in -1i64..=1 {
          for dx in -1i64..=1 {
            let (ny, nx) = (y + dy, x + dx);
            if ny < 0 || nx < 0 || ny >= h as i64 || nx >= w as i64 {
              continue;
            }
            let q = ny as usize * w + nx as usize;
            if marked[q] && labels[q] == 0 {
              labels[q] = next;
              stack.push(q);
            }
          }
        }
      }
    }
  } else {
    let mut next = 0i64;
    let mut seen = vec![false; n];
    for start in 0..n {
      if seen[start] {
        continue;
      }
      let level = gray[start];
      let mut plateau = vec![start];
      seen[start] = true;
      let mut is_minimum = true;
      let mut k = 0;
      while k < plateau.len() {
        let (y, x) = (plateau[k] / w, plateau[k] % w);
        k += 1;
        for dy in -1i64..=1 {
          for dx in -1i64..=1 {
            let ny = y as i64 + dy;
            let nx = x as i64 + dx;
            if (dy == 0 && dx == 0)
              || ny < 0
              || nx < 0
              || ny >= h as i64
              || nx >= w as i64
            {
              continue;
            }
            let j = ny as usize * w + nx as usize;
            if gray[j] < level {
              is_minimum = false;
            } else if gray[j] == level && !seen[j] {
              seen[j] = true;
              plateau.push(j);
            }
          }
        }
      }
      if is_minimum {
        next += 1;
        for &p in &plateau {
          labels[p] = next;
        }
      }
    }
  }

  let mut queued = vec![false; n];
  let mut heap = std::collections::BinaryHeap::new();
  let mut seq = 0u64;
  for i in 0..n {
    if labels[i] > 0 {
      queued[i] = true;
      heap.push(std::cmp::Reverse((total_order_key(gray[i]), seq, i)));
      seq += 1;
    }
  }
  while let Some(std::cmp::Reverse((_, _, i))) = heap.pop() {
    let (y, x) = (i / w, i % w);
    let mut neighbors = Vec::with_capacity(8);
    for dy in -1i64..=1 {
      for dx in -1i64..=1 {
        let ny = y as i64 + dy;
        let nx = x as i64 + dx;
        if (dy == 0 && dx == 0)
          || ny < 0
          || nx < 0
          || ny >= h as i64
          || nx >= w as i64
        {
          continue;
        }
        neighbors.push(ny as usize * w + nx as usize);
      }
    }
    if labels[i] == 0 {
      let mut basin = 0i64;
      let mut contested = false;
      for &j in &neighbors {
        if labels[j] > 0 {
          if basin == 0 {
            basin = labels[j];
          } else if basin != labels[j] {
            contested = true;
          }
        }
      }
      if contested {
        labels[i] = -1;
        continue;
      }
      labels[i] = basin;
    }
    for &j in &neighbors {
      if !queued[j] && labels[j] == 0 {
        queued[j] = true;
        heap.push(std::cmp::Reverse((total_order_key(gray[j]), seq, j)));
        seq += 1;
      }
    }
  }

  Ok(Expr::List(
    (0..h)
      .map(|y| {
        Expr::List(
          (0..w)
            .map(|x| Expr::Integer(labels[y * w + x].max(0) as i128))
            .collect::<Vec<_>>()
            .into(),
        )
      })
      .collect::<Vec<_>>()
      .into(),
  ))
}

/// MorphologicalGraph[image] — the graph of the skeleton of the nonzero
/// pixels of an image. Its vertices are the skeleton's end points, branch
/// points and isolated points (touching ones merged into one vertex, placed
/// at their centroid, with `y` pointing up as in `ImageDimensions`), and its
/// edges are the skeleton arcs joining them. A closed loop without any
/// branch point becomes a single vertex. Vertices are numbered in raster
/// order of their first pixel. Trailing options are passed on to `Graph`.
pub fn morphological_graph_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let unevaluated = || unevaluated("MorphologicalGraph", args);
  if args.is_empty() {
    return Ok(unevaluated());
  }
  let Some((w, h, gray)) = image_gray_plane(&args[0]) else {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "MorphologicalGraph::imginv: Expecting an image or graphics instead \
       of ",
      &args[0],
      ".",
    ));
    return Ok(unevaluated());
  };
  if !args[1..]
    .iter()
    .all(|a| matches!(a, Expr::Rule { .. } | Expr::RuleDelayed { .. }))
  {
    return Ok(unevaluated());
  }
  let mut skeleton: Vec<bool> = gray.iter().map(|&v| v != 0.0).collect();
  thin_to_skeleton(&mut skeleton, w, h);

  // Vertices sit at end points (one run of neighbors), branch points (three
  // or more runs) and isolated pixels.
  let is_vertex_pixel: Vec<bool> = (0..w * h)
    .map(|i| {
      skeleton[i] && {
        let ring = pixel_ring(&skeleton, w, h, i / w, i % w);
        ring_runs(ring) != 2
      }
    })
    .collect();
  let vertex_of = connected_components(&is_vertex_pixel, w, h);
  let mut vertex_count = vertex_of.iter().flatten().max().map_or(0, |l| l + 1);
  let mut sums = vec![(0.0f64, 0.0f64, 0usize); vertex_count];
  for (i, label) in vertex_of.iter().enumerate() {
    if let Some(v) = label {
      sums[*v].0 += (i % w) as f64 + 0.5;
      sums[*v].1 += h as f64 - ((i / w) as f64 + 0.5);
      sums[*v].2 += 1;
    }
  }
  let mut coordinates: Vec<(f64, f64)> = sums
    .iter()
    .map(|&(sx, sy, c)| (sx / c as f64, sy / c as f64))
    .collect();

  // The arcs are the chains of the remaining skeleton pixels, traced from
  // each vertex along unvisited arc pixels to the vertex they reach; the
  // number of steps is the edge's weight. (Two arms leaving one branch
  // point can touch diagonally, so they are traced, not merged.)
  let on_arc: Vec<bool> = (0..w * h)
    .map(|i| skeleton[i] && !is_vertex_pixel[i])
    .collect();
  let neighbors = |i: usize| -> Vec<usize> {
    let (y, x) = ((i / w) as i64, (i % w) as i64);
    let mut out = Vec::with_capacity(8);
    // Orthogonal neighbors first: a chain steps along them when it can.
    for (dy, dx) in [
      (-1, 0),
      (0, -1),
      (0, 1),
      (1, 0),
      (-1, -1),
      (-1, 1),
      (1, -1),
      (1, 1),
    ] {
      let (ny, nx) = (y + dy, x + dx);
      if ny >= 0 && nx >= 0 && ny < h as i64 && nx < w as i64 {
        out.push(ny as usize * w + nx as usize);
      }
    }
    out
  };
  let mut visited = vec![false; w * h];
  let mut weighted: std::collections::BTreeMap<(usize, usize), i128> =
    std::collections::BTreeMap::new();
  for start in 0..w * h {
    let Some(from) = vertex_of[start] else {
      continue;
    };
    for first in neighbors(start) {
      if let Some(to) = vertex_of[first] {
        // Two vertices side by side.
        if to != from {
          weighted.entry((from.min(to), from.max(to))).or_insert(1);
        }
        continue;
      }
      if !on_arc[first] || visited[first] {
        continue;
      }
      visited[first] = true;
      let (mut prev, mut cur, mut steps) = (start, first, 1i128);
      loop {
        let next = neighbors(cur);
        if let Some(&end) = next
          .iter()
          .find(|&&n| n != prev && n != start && vertex_of[n].is_some())
        {
          let to = vertex_of[end].unwrap();
          if to != from || steps > 1 {
            weighted
              .entry((from.min(to), from.max(to)))
              .or_insert(steps + 1);
          }
          break;
        }
        let Some(&step) = next.iter().find(|&&n| on_arc[n] && !visited[n])
        else {
          break;
        };
        visited[step] = true;
        prev = cur;
        cur = step;
        steps += 1;
      }
    }
  }
  // A closed loop without any branch point: its one vertex is the loop's
  // first pixel.
  for i in 0..w * h {
    if on_arc[i] && !visited[i] {
      coordinates
        .push(((i % w) as f64 + 0.5, h as f64 - ((i / w) as f64 + 0.5)));
      vertex_count += 1;
      let mut stack = vec![i];
      visited[i] = true;
      while let Some(p) = stack.pop() {
        for n in neighbors(p) {
          if on_arc[n] && !visited[n] {
            visited[n] = true;
            stack.push(n);
          }
        }
      }
    }
  }
  let edges: Vec<(usize, usize)> = weighted.keys().copied().collect();
  let weights: Vec<Expr> =
    weighted.values().map(|&s| Expr::Integer(s)).collect();

  let rule = |name: &str, value: Expr| Expr::Rule {
    pattern: Box::new(Expr::Identifier(name.to_string())),
    replacement: Box::new(value),
  };
  let mut graph_args = vec![
    Expr::List(
      (1..=vertex_count as i128)
        .map(Expr::Integer)
        .collect::<Vec<_>>()
        .into(),
    ),
    Expr::List(
      edges
        .iter()
        .map(|&(u, v)| Expr::FunctionCall {
          name: "UndirectedEdge".to_string(),
          args: vec![
            Expr::Integer(u as i128 + 1),
            Expr::Integer(v as i128 + 1),
          ]
          .into(),
        })
        .collect::<Vec<_>>()
        .into(),
    ),
  ];
  if !weights.is_empty() {
    graph_args.push(rule("EdgeWeight", Expr::List(weights.into())));
  }
  graph_args.push(rule(
    "VertexCoordinates",
    Expr::List(
      coordinates
        .iter()
        .map(|&(x, y)| Expr::List(vec![Expr::Real(x), Expr::Real(y)].into()))
        .collect::<Vec<_>>()
        .into(),
    ),
  ));
  graph_args.extend(args[1..].iter().cloned());
  crate::evaluator::evaluate_function_call_ast("Graph", &graph_args)
}

/// The pixel levels FindThreshold bins: one value per pixel (the channel
/// mean of a multichannel one), with the image type.
fn threshold_levels(data: &[f64], channels: usize, ty: ImageType) -> Vec<f64> {
  data
    .chunks(channels.max(1))
    .map(|px| {
      let px = if channels >= 3 { &px[..3] } else { &px[..1] };
      if ty == ImageType::Real64 {
        px.iter().sum::<f64>() / px.len() as f64
      } else {
        let sum: f32 = px.iter().map(|&v| v as f32).sum();
        (sum / px.len() as f32) as f64
      }
    })
    .collect()
}

/// FindThreshold's default "Cluster" method: Otsu's between-class variance
/// maximization over a histogram. An integer image is binned on its raw
/// levels (256 for Byte, 65536 for Bit16); a real one in 256 bins spanning
/// its own range. The first bin that maximizes the variance closes the
/// lower class and is the threshold; when only two levels occur it is the
/// one midway between them, and a constant image gives 1.
pub fn find_threshold_value(
  data: &[f64],
  channels: usize,
  ty: ImageType,
) -> Expr {
  let levels = threshold_levels(data, channels, ty);
  otsu_threshold(&levels, ty, false).unwrap_or(Expr::Real(1.0))
}

/// Otsu's threshold of `levels` (see `find_threshold_value`), or None when
/// they are all equal. `unit_bins` bins real levels on [0, 1] instead of
/// their own range (MorphologicalBinarize's default).
fn otsu_threshold(
  levels: &[f64],
  ty: ImageType,
  unit_bins: bool,
) -> Option<Expr> {
  let (lo, hi) = levels
    .iter()
    .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &v| {
      (a.min(v), b.max(v))
    });
  if levels.is_empty() || lo >= hi {
    return None;
  }
  let max_level = match ty {
    ImageType::Bit => Some(1.0),
    ImageType::Byte => Some(255.0),
    ImageType::Bit16 => Some(65535.0),
    ImageType::Real32 | ImageType::Real64 => None,
  };
  let (lo, hi) = if unit_bins { (0.0, 1.0) } else { (lo, hi) };
  let (bins, width) = match max_level {
    Some(m) => (m as usize + 1, 1.0 / m),
    None => (256, (hi - lo) / 256.0),
  };
  let bin_of = |v: f64| match max_level {
    Some(m) => (v * m).round().clamp(0.0, m) as usize,
    None => (((v - lo) / width).max(0.0) as usize).min(bins - 1),
  };
  let value_of = |k: f64| match max_level {
    Some(_) => k * width,
    None => lo + k * width,
  };
  let mut counts = vec![0.0f64; bins];
  for &v in levels {
    counts[bin_of(v)] += 1.0;
  }
  let occupied: Vec<usize> = (0..bins).filter(|&k| counts[k] > 0.0).collect();
  if let [a, b] = occupied.as_slice() {
    if ty == ImageType::Bit {
      return Some(Expr::FunctionCall {
        name: "Rational".to_string(),
        args: vec![Expr::Integer(1), Expr::Integer(2)].into(),
      });
    }
    return Some(Expr::Real(value_of((*a + *b) as f64 / 2.0)));
  }
  let total = levels.len() as f64;
  let moment: f64 = (0..bins).map(|k| k as f64 * counts[k]).sum();
  let (mut below, mut moment_below) = (0.0, 0.0);
  let (mut best_variance, mut best_bin) = (-1.0f64, 0usize);
  for (k, &count) in counts.iter().enumerate() {
    below += count;
    moment_below += k as f64 * count;
    let above = total - below;
    if below == 0.0 || above == 0.0 {
      continue;
    }
    let difference = moment_below / below - (moment - moment_below) / above;
    let variance = below * above * difference * difference;
    if variance > best_variance {
      best_variance = variance;
      best_bin = k;
    }
  }
  Some(Expr::Real(value_of(best_bin as f64)))
}

/// FindThreshold[image] / FindThreshold[data] with the default method.
pub fn find_threshold_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  match &args[0] {
    Expr::Image {
      channels,
      data,
      image_type,
      ..
    } => Ok(find_threshold_value(data, *channels as usize, *image_type)),
    other => {
      let mut values = Vec::new();
      fn collect(e: &Expr, out: &mut Vec<f64>) -> bool {
        match e {
          Expr::List(items) => items.iter().all(|i| collect(i, out)),
          _ => crate::functions::math_ast::try_eval_to_f64(e)
            .map(|v| out.push(v))
            .is_some(),
        }
      }
      if matches!(other, Expr::List(_)) && collect(other, &mut values) {
        return Ok(find_threshold_value(&values, 1, ImageType::Real32));
      }
      Ok(unevaluated("FindThreshold", args))
    }
  }
}

/// MorphologicalBinarize[img, {t1, t2}] / [img, t] — hysteresis
/// binarization: pixels strictly above t2 seed regions that grow through
/// 8-connected pixels strictly above t1. A scalar t means {0.8 t, t},
/// a one-element list {t} means {t, t}. Multichannel pixels compare on
/// their channel MEAN (f32; unlike DistanceTransform's luminance).
/// Without thresholds, t is Otsu's threshold of the image binned on [0, 1]
/// (FindThreshold bins it on its own range).
pub fn morphological_binarize_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let unevaluated = || unevaluated("MorphologicalBinarize", args);
  let Expr::Image {
    width,
    height,
    channels,
    ref data,
    image_type,
    ..
  } = args[0]
  else {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "MorphologicalBinarize::imginv: Expecting an image or graphics instead of ",
      &args[0],
      ".",
    ));
    return Ok(unevaluated());
  };
  let num = crate::functions::math_ast::try_eval_to_f64;
  let default_threshold;
  let spec = if let Some(spec) = args.get(1) {
    spec
  } else {
    let levels = threshold_levels(data, channels as usize, image_type);
    default_threshold =
      otsu_threshold(&levels, image_type, true).unwrap_or(Expr::Real(1.0));
    &default_threshold
  };
  let thresholds = match spec {
    Expr::List(ts) if ts.len() == 1 => num(&ts[0]).map(|t| (t, t)),
    Expr::List(ts) if ts.len() == 2 => num(&ts[0]).zip(num(&ts[1])),
    Expr::List(_) => None,
    e => num(e).map(|t| (0.8 * t, t)),
  };
  let Some((t1, t2)) = thresholds else {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "MorphologicalBinarize::bdarg2: Invalid threshold specification ",
      spec,
      ".",
    ));
    return Ok(unevaluated());
  };

  let (w, h, ch) = (width as usize, height as usize, channels as usize);
  let n = w * h;
  let gray = |i: usize| -> f64 {
    let px = &data[i * ch..(i + 1) * ch];
    if ch >= 3 {
      let m = (px[0] as f32 + px[1] as f32 + px[2] as f32) / 3.0f32;
      m as f64
    } else {
      (px[0] as f32) as f64
    }
  };

  // Seed pixels flood through weak pixels with 8-connectivity.
  let mut out = vec![0.0f64; n];
  let mut stack: Vec<usize> = Vec::new();
  for i in 0..n {
    if gray(i) > t2 {
      out[i] = 1.0;
      stack.push(i);
    }
  }
  while let Some(i) = stack.pop() {
    let (x, y) = ((i % w) as isize, (i / w) as isize);
    for dy in -1..=1isize {
      for dx in -1..=1isize {
        let (nx, ny) = (x + dx, y + dy);
        if nx < 0 || ny < 0 || nx >= w as isize || ny >= h as isize {
          continue;
        }
        let j = ny as usize * w + nx as usize;
        if out[j] == 0.0 && gray(j) > t1 {
          out[j] = 1.0;
          stack.push(j);
        }
      }
    }
  }

  Ok(Expr::Image {
    color_space: None,
    display_size: None,
    width,
    height,
    channels: 1,
    data: Arc::new(out),
    image_type: ImageType::Bit,
  })
}

/// ImageValue[img, {x, y}] / [img, {pos1, pos2, ...}] — bilinear sample
/// in the image coordinate system (x from the left edge, y up from the
/// bottom edge, pixel centers at half-integers) with zero padding
/// outside. Real32 images compute in f32, everything else in f64.
/// `ImageValuePositions[image, val]` / `ImageValuePositions[image, val, d]`:
/// the `{x, y}` pixel centers (x from the left, y from the bottom) of the
/// pixels whose channels all lie within `d` (default 0) of `val`, row by row
/// from the top. `val` is a number, a list of channel values, a color
/// directive, or `"Max"`/`"Min"` (the brightest/darkest pixels of a
/// single-channel image). A "Byte" image takes `val` on its 0–255 scale
/// when it exceeds 1.
pub fn image_value_positions_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let unevaluated = || unevaluated("ImageValuePositions", args);
  let Expr::Image {
    width,
    height,
    channels,
    ref data,
    image_type,
    ..
  } = args[0]
  else {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "ImageValuePositions::imginv: Expecting an image or graphics instead of ",
      &args[0],
      ".",
    ));
    return Ok(unevaluated());
  };
  let (w, h, ch) = (width as usize, height as usize, channels as usize);
  let tolerance = match args.get(2) {
    Some(d) => match crate::functions::math_ast::try_eval_to_f64(d) {
      Some(v) if v >= 0.0 => v,
      _ => return Ok(unevaluated()),
    },
    None => 0.0,
  };
  let pixel = |i: usize| &data[i * ch..(i + 1) * ch];
  // "Max"/"Min" of a single-channel image.
  let target: Vec<f64> = match &args[1] {
    Expr::String(s) if (s == "Max" || s == "Min") && ch == 1 => {
      let values = data.iter().copied();
      let v = if s == "Max" {
        values.fold(f64::NEG_INFINITY, f64::max)
      } else {
        values.fold(f64::INFINITY, f64::min)
      };
      vec![v]
    }
    Expr::List(items) => {
      match items
        .iter()
        .map(crate::functions::math_ast::try_eval_to_f64)
        .collect::<Option<Vec<f64>>>()
      {
        Some(v) if v.len() == ch => v,
        _ => return Ok(unevaluated()),
      }
    }
    other => {
      if let Some(v) = crate::functions::math_ast::try_eval_to_f64(other) {
        vec![v; ch]
      } else if let Some((r, g, b, a)) = color_directive_to_rgb(other) {
        match ch {
          1 if r == g && g == b => vec![r],
          1 => vec![0.299 * r + 0.587 * g + 0.114 * b],
          3 => vec![r, g, b],
          4 => vec![r, g, b, a.unwrap_or(1.0)],
          _ => return Ok(unevaluated()),
        }
      } else {
        return Ok(unevaluated());
      }
    }
  };
  let target: Vec<f64> =
    if image_type == ImageType::Byte && target.iter().any(|v| *v > 1.0) {
      target.iter().map(|v| v / 255.0).collect()
    } else {
      target
    };
  let mut positions = Vec::new();
  for row in 0..h {
    for col in 0..w {
      let p = pixel(row * w + col);
      let within = p
        .iter()
        .zip(&target)
        .all(|(v, t)| (v - t).abs() <= tolerance + 1e-12 * t.abs().max(1.0));
      if within {
        positions.push(Expr::List(
          vec![
            Expr::Real(col as f64 + 0.5),
            Expr::Real((h - row) as f64 - 0.5),
          ]
          .into(),
        ));
      }
    }
  }
  Ok(Expr::List(positions.into()))
}

pub fn image_value_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unevaluated = || unevaluated("ImageValue", args);
  let Expr::Image {
    width,
    height,
    channels,
    ref data,
    image_type,
    ..
  } = args[0]
  else {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "ImageValue::imginv: Expecting an image or graphics instead of ",
      &args[0],
      ".",
    ));
    return Ok(unevaluated());
  };
  let (w, h, ch) = (width as usize, height as usize, channels as usize);

  let coord = |e: &Expr| -> Option<(f64, f64)> {
    let Expr::List(xy) = e else { return None };
    if xy.len() != 2 {
      return None;
    }
    let x = crate::functions::math_ast::try_eval_to_f64(&xy[0])?;
    let y = crate::functions::math_ast::try_eval_to_f64(&xy[1])?;
    (x.is_finite() && y.is_finite()).then_some((x, y))
  };

  // Distinguish a single point {x, y} from a list of points.
  enum Spec {
    One((f64, f64)),
    Many(Vec<(f64, f64)>),
  }
  let spec = (|| -> Option<Spec> {
    match &args[1] {
      Expr::List(items)
        if items.len() == 2 && !matches!(&items[0], Expr::List(_)) =>
      {
        Some(Spec::One(coord(&args[1])?))
      }
      Expr::List(items) => {
        let pts: Option<Vec<_>> = items.iter().map(coord).collect();
        Some(Spec::Many(pts?))
      }
      _ => None,
    }
  })();
  let Some(spec) = spec else {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "ImageValue::imgrng: The specified argument ",
      &args[1],
      " should be an image, a graphics object or a list of coordinates.",
    ));
    return Ok(unevaluated());
  };

  // Pixel accessor by 0-based column and bottom-based row, 0 outside.
  let pixel = |col: i64, brow: i64, c: usize| -> f64 {
    if col < 0 || brow < 0 || col >= w as i64 || brow >= h as i64 {
      0.0
    } else {
      let row = h - 1 - brow as usize;
      data[(row * w + col as usize) * ch + c]
    }
  };
  // Tensor-product weighted sum in f64. Real32 images snap their pixel
  // values to f32 and round the final result to f32 (pinned against
  // wolframscript to the last bit; a nested-lerp form differs by 1 ULP).
  let real32 = image_type == ImageType::Real32;
  let sample = |x: f64, y: f64, c: usize| -> f64 {
    let gx = x - 0.5;
    let gy = y - 0.5;
    let (j0f, k0f) = (gx.floor(), gy.floor());
    let (fx, fy) = (gx - j0f, gy - k0f);
    let (j0, k0) = (j0f as i64, k0f as i64);
    let p = |dj: i64, dk: i64| {
      let v = pixel(j0 + dj, k0 + dk, c);
      if real32 { (v as f32) as f64 } else { v }
    };
    let v = (1.0 - fx) * (1.0 - fy) * p(0, 0)
      + fx * (1.0 - fy) * p(1, 0)
      + (1.0 - fx) * fy * p(0, 1)
      + fx * fy * p(1, 1);
    if real32 { (v as f32) as f64 } else { v }
  };
  let value_at = |x: f64, y: f64| -> Expr {
    if ch == 1 {
      Expr::Real(sample(x, y, 0))
    } else {
      Expr::List(
        (0..ch)
          .map(|c| Expr::Real(sample(x, y, c)))
          .collect::<Vec<_>>()
          .into(),
      )
    }
  };

  Ok(match spec {
    Spec::One((x, y)) => value_at(x, y),
    Spec::Many(pts) => Expr::List(
      pts
        .iter()
        .map(|&(x, y)| value_at(x, y))
        .collect::<Vec<_>>()
        .into(),
    ),
  })
}

/// Priority-flood morphological reconstruction by erosion over `mask`
/// (per channel plane): the result is the smallest R >= mask with
/// R <= marker that is stable under neighborhood erosion. Used by
/// FillingTransform; `corner_neighbors` selects 4- vs 8-connectivity.
fn reconstruct_by_erosion(
  mask: &[f64],
  marker: &[f64],
  w: usize,
  h: usize,
  corner_neighbors: bool,
) -> Vec<f64> {
  use std::cmp::Reverse;
  use std::collections::BinaryHeap;
  let mut r: Vec<f64> =
    mask.iter().zip(marker).map(|(&i, &m)| i.max(m)).collect();
  // Pixel values are non-negative, so the IEEE bit pattern orders them.
  let mut heap: BinaryHeap<(Reverse<u64>, usize)> =
    (0..r.len()).map(|i| (Reverse(r[i].to_bits()), i)).collect();
  let mut done = vec![false; r.len()];
  while let Some((Reverse(bits), i)) = heap.pop() {
    if done[i] || f64::from_bits(bits) > r[i] {
      continue;
    }
    done[i] = true;
    let (x, y) = (i % w, i / w);
    let mut relax =
      |nx: isize, ny: isize, heap: &mut BinaryHeap<(Reverse<u64>, usize)>| {
        if nx < 0 || ny < 0 || nx >= w as isize || ny >= h as isize {
          return;
        }
        let j = ny as usize * w + nx as usize;
        let cand = mask[j].max(r[i]);
        if cand < r[j] {
          r[j] = cand;
          heap.push((Reverse(cand.to_bits()), j));
        }
      };
    let (xi, yi) = (x as isize, y as isize);
    relax(xi - 1, yi, &mut heap);
    relax(xi + 1, yi, &mut heap);
    relax(xi, yi - 1, &mut heap);
    relax(xi, yi + 1, &mut heap);
    if corner_neighbors {
      relax(xi - 1, yi - 1, &mut heap);
      relax(xi + 1, yi - 1, &mut heap);
      relax(xi - 1, yi + 1, &mut heap);
      relax(xi + 1, yi + 1, &mut heap);
    }
  }
  r
}

/// Marker plane for hole filling: the image itself on the border,
/// `interior` (a large value or mask + h) inside.
fn filling_marker(mask: &[f64], w: usize, h: usize, add: f64) -> Vec<f64> {
  (0..mask.len())
    .map(|i| {
      let (x, y) = (i % w, i / w);
      if x == 0 || y == 0 || x == w - 1 || y == h - 1 {
        mask[i]
      } else if add.is_infinite() {
        f64::INFINITY
      } else {
        mask[i] + add
      }
    })
    .collect()
}

/// FillingTransform[img] / [img, h] / [img, marker] — fill extended
/// minima (holes) per channel. Decoded from wolframscript probes:
/// - plain form: flood from the border with 4-connectivity;
/// - depth form: reconstruction with interior marker mask+h and
///   8-connectivity; Bit becomes Real32, Byte/Bit16 stay quantized;
/// - marker form: per-pixel I + (F - I) * m where F is the plain fill
///   and m is the largest (clamped) marker value in each 4-connected
///   basin; the result is Real64 for Real64 inputs and Real32 otherwise.
///   DeleteSmallComponents[m] / [m, n] replaces the positive integers of a label
///   matrix with 0 wherever their component's tally is `n` or fewer (default
///   n = 0, i.e. a no-op). Each distinct nonzero value is one component.
pub fn delete_small_components_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let unevaluated = || Ok(unevaluated("DeleteSmallComponents", args));
  if args.is_empty() || args.len() > 2 {
    return unevaluated();
  }
  if matches!(&args[0], Expr::Image { .. }) {
    return delete_small_image_components(args);
  }
  let Expr::List(rows) = &args[0] else {
    return unevaluated();
  };
  // Parse the integer label matrix and tally each nonzero label.
  let mut mat: Vec<Vec<i128>> = Vec::with_capacity(rows.len());
  let mut counts: std::collections::HashMap<i128, usize> =
    std::collections::HashMap::new();
  for r in rows {
    let Expr::List(cells) = r else {
      return unevaluated();
    };
    let mut row = Vec::with_capacity(cells.len());
    for c in cells {
      let Some(v) = crate::functions::math_ast::try_eval_to_f64(c) else {
        return unevaluated();
      };
      if v.fract() != 0.0 {
        return unevaluated();
      }
      let iv = v as i128;
      if iv != 0 {
        *counts.entry(iv).or_insert(0) += 1;
      }
      row.push(iv);
    }
    mat.push(row);
  }
  // Threshold: components with `n` or fewer pixels are deleted (default 0).
  let n = match args.get(1) {
    None => 0usize,
    Some(e) => match crate::functions::math_ast::try_eval_to_f64(e) {
      Some(v) if v >= 0.0 && v.fract() == 0.0 => v as usize,
      _ => return unevaluated(),
    },
  };
  let out: Vec<Expr> = mat
    .into_iter()
    .map(|row| {
      Expr::List(
        row
          .into_iter()
          .map(|v| {
            let keep = v != 0 && counts.get(&v).copied().unwrap_or(0) > n;
            Expr::Integer(if keep { v } else { 0 })
          })
          .collect::<Vec<_>>()
          .into(),
      )
    })
    .collect();
  Ok(Expr::List(out.into()))
}

/// ComponentMeasurements[labelmatrix, property] measures each labeled
/// component of a label matrix (each distinct nonzero value is a component).
/// Returns a list of `label -> value` rules sorted by label. Supported
/// properties: "Count" (pixel count), "Area" (count as a real), and "Label"
/// (the label itself), "LabelCount" (the number of components) and
/// "Centroid" (the mean pixel center in image coordinates, for matrices);
/// a list of properties yields a tuple per component.
pub fn component_measurements_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let unevaluated = || Ok(unevaluated("ComponentMeasurements", args));
  if args.len() != 2 {
    return unevaluated();
  }
  // An image is measured through its morphological components.
  if matches!(&args[0], Expr::Image { .. }) {
    let labels = crate::evaluator::evaluate_expr_to_expr(&call(
      "MorphologicalComponents",
      vec![args[0].clone()],
    ))?;
    if !matches!(labels, Expr::List(_)) {
      return unevaluated();
    }
    return component_measurements_ast(&[labels, args[1].clone()]);
  }
  let Expr::List(rows) = &args[0] else {
    return unevaluated();
  };
  // Parse the label array (a matrix, or a rank-3 array of voxels) and collect
  // cell counts per nonzero label, keyed by the label's integer value
  // (component labels are integers).
  let mut counts: std::collections::BTreeMap<i128, usize> =
    std::collections::BTreeMap::new();
  fn leaves<'a>(e: &'a Expr, depth: usize, out: &mut Vec<&'a Expr>) -> bool {
    match e {
      Expr::List(items) if depth > 0 => {
        items.iter().all(|i| leaves(i, depth - 1, out))
      }
      Expr::List(_) => false,
      other if depth == 0 => {
        out.push(other);
        true
      }
      _ => false,
    }
  }
  let rank = if matches!(rows.first(), Some(Expr::List(r)) if matches!(r.first(), Some(Expr::List(_))))
  {
    3
  } else {
    2
  };
  let mut cells = Vec::new();
  if !leaves(&args[0], rank, &mut cells) {
    return unevaluated();
  }
  // Sums of the pixel-center coordinates per label (matrices only), in the
  // standard image coordinate system: column `j` (0-based) is centered at
  // x = j + 1/2 and row `i` (top row first) at y = height - i - 1/2.
  let mut coord_sums: std::collections::BTreeMap<i128, (f64, f64)> =
    std::collections::BTreeMap::new();
  let (height, width) = match rows.first() {
    Some(Expr::List(r))
      if rank == 2
        && rows
          .iter()
          .all(|row| matches!(row, Expr::List(x) if x.len() == r.len())) =>
    {
      (rows.len(), r.len())
    }
    _ => (0, 0),
  };
  for (idx, c) in cells.into_iter().enumerate() {
    let Some(v) = crate::functions::math_ast::try_eval_to_f64(c) else {
      return unevaluated();
    };
    if v == 0.0 {
      continue;
    }
    if v.fract() != 0.0 {
      return unevaluated(); // non-integer labels are not supported
    }
    *counts.entry(v as i128).or_insert(0) += 1;
    if let Some(i) = idx.checked_div(width) {
      let j = idx % width;
      let sum = coord_sums.entry(v as i128).or_insert((0.0, 0.0));
      sum.0 += j as f64 + 0.5;
      sum.1 += height as f64 - i as f64 - 0.5;
    }
  }

  // Which properties to report (a single property or a list of them).
  let props: Vec<String> = match &args[1] {
    Expr::String(s) => vec![s.clone()],
    Expr::List(items) => {
      let mut v = Vec::with_capacity(items.len());
      for it in items {
        match it {
          Expr::String(s) => v.push(s.clone()),
          _ => return unevaluated(),
        }
      }
      v
    }
    _ => return unevaluated(),
  };
  let single = matches!(&args[1], Expr::String(_));

  let label_count = counts.len();
  let measure = |prop: &str, label: i128, count: usize| -> Option<Expr> {
    match prop {
      "LabelCount" => Some(Expr::Integer(label_count as i128)),
      "Count" => Some(Expr::Integer(count as i128)),
      "Area" => Some(Expr::Real(count as f64)),
      // The radius of the disk with the same area.
      "EquivalentDiskRadius" => {
        Some(Expr::Real((count as f64 / std::f64::consts::PI).sqrt()))
      }
      "Label" => Some(Expr::Integer(label)),
      // The mean of the component's pixel centers.
      "Centroid" => coord_sums.get(&label).map(|&(sx, sy)| {
        let n = count as f64;
        Expr::List(vec![Expr::Real(sx / n), Expr::Real(sy / n)].into())
      }),
      _ => None,
    }
  };

  let mut rules = Vec::with_capacity(counts.len());
  for (&label, &count) in &counts {
    let value = if single {
      match measure(&props[0], label, count) {
        Some(v) => v,
        None => return unevaluated(),
      }
    } else {
      let mut tuple = Vec::with_capacity(props.len());
      for p in &props {
        match measure(p, label, count) {
          Some(v) => tuple.push(v),
          None => return unevaluated(),
        }
      }
      Expr::List(tuple.into())
    };
    rules.push(rule_expr(Expr::Integer(label), value));
  }
  Ok(Expr::List(rules.into()))
}

/// Gray levels of an image as rows of pixels (top row first); color
/// images use the channel mean. `None` for anything that is not an image.
fn image_gray_matrix(e: &Expr) -> Option<Vec<Vec<f64>>> {
  let Expr::Image {
    width,
    height,
    channels,
    data,
    ..
  } = e
  else {
    return None;
  };
  let (w, h, ch) = (*width as usize, *height as usize, *channels as usize);
  let gray = |i: usize| -> f64 {
    let px = &data[i * ch..(i + 1) * ch];
    if ch >= 3 {
      ((px[0] as f32 + px[1] as f32 + px[2] as f32) / 3.0f32) as f64
    } else {
      (px[0] as f32) as f64
    }
  };
  Some(
    (0..h)
      .map(|y| (0..w).map(|x| gray(y * w + x)).collect())
      .collect(),
  )
}

/// MorphologicalPerimeter[image] / [image, t] gives a binary image of the
/// foreground pixels (values above `t`, default 0) that touch a background
/// pixel horizontally or vertically.
pub fn morphological_perimeter_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let unevaluated = || unevaluated("MorphologicalPerimeter", args);
  let (Expr::Image { width, height, .. }, Some(mat)) =
    (&args[0], image_gray_matrix(&args[0]))
  else {
    // A numerical array is valid input that is not computed yet.
    if !is_numeric_array(&args[0]) {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "MorphologicalPerimeter::invinp: Expecting an image or a numerical \
         array instead of ",
        &args[0],
        "",
      ));
    }
    return Ok(unevaluated());
  };
  let threshold = match args.get(1) {
    None => 0.0,
    Some(t) => match crate::functions::math_ast::try_eval_to_f64(t) {
      Some(v) => v,
      None => return Ok(unevaluated()),
    },
  };
  let (w, h) = (*width as usize, *height as usize);
  let fg = |y: i64, x: i64| -> Option<bool> {
    if y < 0 || x < 0 || y >= h as i64 || x >= w as i64 {
      None
    } else {
      Some(mat[y as usize][x as usize] > threshold)
    }
  };
  let mut out = vec![0.0f64; w * h];
  for y in 0..h as i64 {
    for x in 0..w as i64 {
      if fg(y, x) != Some(true) {
        continue;
      }
      let touches_background = [(-1, 0), (1, 0), (0, -1), (0, 1)]
        .iter()
        .any(|&(dy, dx)| fg(y + dy, x + dx) == Some(false));
      if touches_background {
        out[y as usize * w + x as usize] = 1.0;
      }
    }
  }
  Ok(Expr::Image {
    color_space: None,
    display_size: None,
    width: *width,
    height: *height,
    channels: 1,
    data: Arc::new(out),
    image_type: ImageType::Bit,
  })
}

/// MorphologicalComponents[matrix] / [matrix, t] labels the connected
/// foreground components (values above the threshold `t`, default 0) with
/// consecutive integers assigned in raster order of first appearance.
/// Connectivity is 8-way by default; `CornerNeighbors -> False` selects 4-way.
/// `MorphologicalComponents` of a rank-3 array: voxels above the threshold
/// labeled by connected component in scan order, 26-connected (6 with
/// `CornerNeighbors -> False`). `None` for anything but a numeric rank-3
/// array.
fn morphological_components_3d(
  args: &[Expr],
) -> Option<Result<Expr, InterpreterError>> {
  let Expr::List(planes) = args.first()? else {
    return None;
  };
  let Expr::List(first_plane) = planes.first()? else {
    return None;
  };
  let Expr::List(first_row) = first_plane.first()? else {
    return None;
  };
  let dims = [planes.len(), first_plane.len(), first_row.len()];
  let mut values = Vec::with_capacity(dims.iter().product());
  for plane in planes {
    let Expr::List(rows) = plane else { return None };
    if rows.len() != dims[1] {
      return None;
    }
    for row in rows {
      let Expr::List(cells) = row else { return None };
      if cells.len() != dims[2] {
        return None;
      }
      for c in cells {
        values.push(crate::functions::math_ast::try_eval_to_f64(c)?);
      }
    }
  }
  let mut threshold = 0.0f64;
  let mut corner = true;
  for a in &args[1..] {
    match a {
      Expr::Rule {
        pattern,
        replacement,
      }
      | Expr::RuleDelayed {
        pattern,
        replacement,
      } if matches!(pattern.as_ref(), Expr::Identifier(s) if s == "CornerNeighbors") =>
      {
        corner =
          matches!(replacement.as_ref(), Expr::Identifier(s) if s == "True");
      }
      _ => threshold = crate::functions::math_ast::try_eval_to_f64(a)?,
    }
  }
  let offsets: Vec<[i64; 3]> = (-1..=1)
    .flat_map(|a| (-1..=1).flat_map(move |b| (-1..=1).map(move |c| [a, b, c])))
    .filter(|o| *o != [0, 0, 0])
    .filter(|o| corner || o.iter().filter(|v| **v != 0).count() == 1)
    .collect();
  let index = |p: [usize; 3]| (p[0] * dims[1] + p[1]) * dims[2] + p[2];
  let mut labels = vec![0i64; values.len()];
  let mut next = 1i64;
  for i in 0..dims[0] {
    for j in 0..dims[1] {
      for l in 0..dims[2] {
        let start = [i, j, l];
        if values[index(start)] <= threshold || labels[index(start)] != 0 {
          continue;
        }
        labels[index(start)] = next;
        let mut queue = std::collections::VecDeque::from([start]);
        while let Some(p) = queue.pop_front() {
          for o in &offsets {
            let q =
              [p[0] as i64 + o[0], p[1] as i64 + o[1], p[2] as i64 + o[2]];
            if q.iter().zip(&dims).any(|(v, d)| *v < 0 || *v >= *d as i64) {
              continue;
            }
            let q = [q[0] as usize, q[1] as usize, q[2] as usize];
            if values[index(q)] > threshold && labels[index(q)] == 0 {
              labels[index(q)] = next;
              queue.push_back(q);
            }
          }
        }
        next += 1;
      }
    }
  }
  Some(Ok(Expr::List(
    (0..dims[0])
      .map(|i| {
        Expr::List(
          (0..dims[1])
            .map(|j| {
              Expr::List(
                (0..dims[2])
                  .map(|l| Expr::Integer(labels[index([i, j, l])] as i128))
                  .collect::<Vec<_>>()
                  .into(),
              )
            })
            .collect::<Vec<_>>()
            .into(),
        )
      })
      .collect::<Vec<_>>()
      .into(),
  )))
}

pub fn morphological_components_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let unevaluated = || Ok(unevaluated("MorphologicalComponents", args));
  if args.is_empty() {
    return unevaluated();
  }
  if let Some(result) = morphological_components_3d(args) {
    return result;
  }
  // Parse a rectangular numeric matrix, or take the gray levels of an image.
  let mut mat: Vec<Vec<f64>> = Vec::new();
  let mut ncols: Option<usize> = None;
  if let Some(gray) = image_gray_matrix(&args[0]) {
    ncols = gray.first().map(std::vec::Vec::len);
    mat = gray;
  } else {
    let Expr::List(rows) = &args[0] else {
      return unevaluated();
    };
    mat.reserve(rows.len());
    for r in rows {
      let Expr::List(cells) = r else {
        return unevaluated();
      };
      let mut row = Vec::with_capacity(cells.len());
      for c in cells {
        match crate::functions::math_ast::try_eval_to_f64(c) {
          Some(v) => row.push(v),
          None => return unevaluated(),
        }
      }
      match ncols {
        Some(nc) if nc != row.len() => return unevaluated(),
        _ => ncols = Some(row.len()),
      }
      mat.push(row);
    }
  }
  let h = mat.len();
  let w = ncols.unwrap_or(0);
  if h == 0 || w == 0 {
    return Ok(args[0].clone());
  }

  // Optional threshold (a bare number) and CornerNeighbors option.
  let mut threshold = 0.0f64;
  let mut corner = true;
  for a in &args[1..] {
    match a {
      Expr::Rule {
        pattern,
        replacement,
      }
      | Expr::RuleDelayed {
        pattern,
        replacement,
      } if matches!(pattern.as_ref(),
        Expr::Identifier(s) if s == "CornerNeighbors") =>
      {
        corner = matches!(replacement.as_ref(),
          Expr::Identifier(s) if s == "True");
      }
      _ => match crate::functions::math_ast::try_eval_to_f64(a) {
        Some(v) => threshold = v,
        None => return unevaluated(),
      },
    }
  }

  // 8- or 4-connected flood fill in raster order.
  let offsets: &[(i64, i64)] = if corner {
    &[
      (-1, -1),
      (-1, 0),
      (-1, 1),
      (0, -1),
      (0, 1),
      (1, -1),
      (1, 0),
      (1, 1),
    ]
  } else {
    &[(-1, 0), (0, -1), (0, 1), (1, 0)]
  };
  let fg = |y: usize, x: usize| mat[y][x] > threshold;
  let mut labels = vec![vec![0i64; w]; h];
  let mut next = 1i64;
  for y0 in 0..h {
    for x0 in 0..w {
      if !fg(y0, x0) || labels[y0][x0] != 0 {
        continue;
      }
      let lbl = next;
      next += 1;
      let mut queue = std::collections::VecDeque::new();
      labels[y0][x0] = lbl;
      queue.push_back((y0, x0));
      while let Some((cy, cx)) = queue.pop_front() {
        for &(dy, dx) in offsets {
          let ny = cy as i64 + dy;
          let nx = cx as i64 + dx;
          if ny < 0 || nx < 0 || ny >= h as i64 || nx >= w as i64 {
            continue;
          }
          let (ny, nx) = (ny as usize, nx as usize);
          if fg(ny, nx) && labels[ny][nx] == 0 {
            labels[ny][nx] = lbl;
            queue.push_back((ny, nx));
          }
        }
      }
    }
  }

  let out: Vec<Expr> = labels
    .into_iter()
    .map(|row| {
      Expr::List(
        row
          .into_iter()
          .map(|v| Expr::Integer(v as i128))
          .collect::<Vec<_>>()
          .into(),
      )
    })
    .collect();
  Ok(Expr::List(out.into()))
}

pub fn filling_transform_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unevaluated = || unevaluated("FillingTransform", args);
  let Expr::Image {
    width,
    height,
    channels,
    ref data,
    image_type,
    ..
  } = args[0]
  else {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "FillingTransform::imginv: Expecting an image or graphics instead of ",
      &args[0],
      ".",
    ));
    return Ok(unevaluated());
  };
  let (w, h, ch) = (width as usize, height as usize, channels as usize);
  let n = w * h;

  // Snap stored values to f32 unless the image genuinely holds f64,
  // mirroring wolframscript's Real32 storage of non-Real64 images.
  let snap = |v: f64, t: ImageType| -> f64 {
    if t == ImageType::Real64 {
      v
    } else {
      (v as f32) as f64
    }
  };

  enum Second {
    None,
    Depth(f64),
    Marker(Vec<f64>),
  }
  let second = if args.len() == 2 {
    match &args[1] {
      Expr::Image {
        width: mw,
        height: mh,
        channels: mc,
        data: mdata,
        image_type: mt,
        ..
      } => {
        if *mc != 1 {
          // Multichannel markers echo unevaluated without a message.
          return Ok(unevaluated());
        }
        // The largest clamped marker value per 4-connected basin scales
        // the fill; positions outside a smaller marker read as zero.
        let (mw, mh) = (*mw as usize, *mh as usize);
        let mut m = vec![0.0f64; n];
        for y in 0..h.min(mh) {
          for x in 0..w.min(mw) {
            m[y * w + x] = snap(mdata[y * mw + x], *mt).clamp(0.0, 1.0);
          }
        }
        Second::Marker(m)
      }
      e => match crate::functions::math_ast::try_eval_to_f64(e) {
        Some(v) if v >= 0.0 => Second::Depth(v),
        Some(_) => {
          crate::emit_message(&crate::syntax::format_message_with_expr(
            "FillingTransform::invh: The height specification ",
            e,
            " must be positive.",
          ));
          return Ok(unevaluated());
        }
        None => {
          crate::emit_message(&crate::syntax::format_message_with_expr(
            "FillingTransform::arg2: Expecting either a marker or depth specification as the second argument instead of ",
            e,
            ".",
          ));
          return Ok(unevaluated());
        }
      },
    }
  } else {
    Second::None
  };

  let corner = matches!(second, Second::Depth(_));
  let mut out = vec![0.0f64; n * ch];
  for c in 0..ch {
    let mask: Vec<f64> =
      (0..n).map(|i| snap(data[i * ch + c], image_type)).collect();
    let plane: Vec<f64> = match &second {
      Second::None => {
        let marker = filling_marker(&mask, w, h, f64::INFINITY);
        reconstruct_by_erosion(&mask, &marker, w, h, corner)
      }
      Second::Depth(d) => {
        let marker = filling_marker(&mask, w, h, *d);
        reconstruct_by_erosion(&mask, &marker, w, h, corner)
      }
      Second::Marker(m) => {
        let marker = filling_marker(&mask, w, h, f64::INFINITY);
        let f = reconstruct_by_erosion(&mask, &marker, w, h, corner);
        // Label 4-connected basins (F > mask) and take each basin's
        // largest marker value.
        let mut label = vec![usize::MAX; n];
        let mut basin_m: Vec<f64> = Vec::new();
        for start in 0..n {
          if label[start] != usize::MAX || f[start] <= mask[start] {
            continue;
          }
          let id = basin_m.len();
          basin_m.push(0.0);
          let mut stack = vec![start];
          label[start] = id;
          while let Some(i) = stack.pop() {
            basin_m[id] = basin_m[id].max(m[i]);
            let (x, y) = (i % w, i / w);
            for (nx, ny) in [
              (x.wrapping_sub(1), y),
              (x + 1, y),
              (x, y.wrapping_sub(1)),
              (x, y + 1),
            ] {
              if nx >= w || ny >= h {
                continue;
              }
              let j = ny * w + nx;
              if label[j] == usize::MAX && f[j] > mask[j] {
                label[j] = id;
                stack.push(j);
              }
            }
          }
        }
        (0..n)
          .map(|i| {
            if label[i] == usize::MAX {
              mask[i]
            } else {
              // Linear interpolation between the image and its plain
              // fill: F*m + I*(1-m), in f32 arithmetic unless Real64
              // (each operation rounds — this matches wolframscript
              // bit-exact where I + (F-I)*m does not).
              let mv = basin_m[label[i]];
              if image_type == ImageType::Real64 {
                let m = (mv as f32) as f64;
                f[i] * m + mask[i] * (1.0 - m)
              } else {
                let m = mv as f32;
                let r = f[i] as f32 * m + mask[i] as f32 * (1.0 - m);
                r as f64
              }
            }
          })
          .collect()
      }
    };
    for i in 0..n {
      out[i * ch + c] = plane[i];
    }
  }

  let out_type = match &second {
    Second::None => image_type,
    Second::Depth(_) => match image_type {
      ImageType::Bit => ImageType::Real32,
      t => t,
    },
    Second::Marker(_) => match image_type {
      ImageType::Real64 => ImageType::Real64,
      _ => ImageType::Real32,
    },
  };
  // Quantized types keep their quantization for the depth form.
  if matches!(second, Second::Depth(_)) {
    let scale = match out_type {
      ImageType::Byte => Some(255.0),
      ImageType::Bit16 => Some(65535.0),
      _ => None,
    };
    if let Some(s) = scale {
      for v in &mut out {
        *v = (*v * s).round() / s;
      }
    }
  }

  Ok(Expr::Image {
    color_space: None,
    display_size: None,
    width,
    height,
    channels,
    data: Arc::new(out),
    image_type: out_type,
  })
}

/// One-dimensional squared-distance transform (Felzenszwalb-Huttenlocher
/// lower-envelope-of-parabolas pass). `f` holds source costs, `d` results.
fn edt_pass_1d(f: &[f64], d: &mut [f64]) {
  let n = f.len();
  let mut v = vec![0usize; n];
  let mut z = vec![0.0f64; n + 1];
  let mut k = 0usize;
  z[0] = f64::NEG_INFINITY;
  z[1] = f64::INFINITY;
  for q in 1..n {
    loop {
      let vk = v[k];
      let s = ((f[q] + (q * q) as f64) - (f[vk] + (vk * vk) as f64))
        / (2.0 * (q - vk) as f64);
      if s <= z[k] {
        k -= 1;
      } else {
        k += 1;
        v[k] = q;
        z[k] = s;
        z[k + 1] = f64::INFINITY;
        break;
      }
    }
  }
  k = 0;
  for (q, dq) in d.iter_mut().enumerate() {
    while z[k + 1] < q as f64 {
      k += 1;
    }
    let diff = q as f64 - v[k] as f64;
    *dq = diff * diff + f[v[k]];
  }
}

/// Marker cost for foreground pixels: far larger than any possible
/// squared pixel distance, small enough to stay exact through the passes.
const EDT_FAR: f64 = 1e18;

/// The metric a `DistanceTransform` measures distances in.
#[derive(Clone, Copy, PartialEq, Eq)]
enum EdtMetric {
  Euclidean,
  Manhattan,
  Chessboard,
}

/// Exact city-block (4-neighbor) or chessboard (8-neighbor) distance to
/// the nearest zero-cost pixel, by a forward and a backward sweep.
fn chamfer_distance(
  cost: &[f64],
  w: usize,
  h: usize,
  diagonal: bool,
) -> Vec<f64> {
  let mut d: Vec<f64> = cost
    .iter()
    .map(|&c| if c > 0.0 { f64::INFINITY } else { 0.0 })
    .collect();
  let relax = |d: &mut [f64], x: usize, y: usize, dx: isize, dy: isize| {
    let (nx, ny) = (x as isize + dx, y as isize + dy);
    if nx >= 0 && ny >= 0 && (nx as usize) < w && (ny as usize) < h {
      let cand = d[ny as usize * w + nx as usize] + 1.0;
      if cand < d[y * w + x] {
        d[y * w + x] = cand;
      }
    }
  };
  for y in 0..h {
    for x in 0..w {
      relax(&mut d, x, y, -1, 0);
      relax(&mut d, x, y, 0, -1);
      if diagonal {
        relax(&mut d, x, y, -1, -1);
        relax(&mut d, x, y, 1, -1);
      }
    }
  }
  for y in (0..h).rev() {
    for x in (0..w).rev() {
      relax(&mut d, x, y, 1, 0);
      relax(&mut d, x, y, 0, 1);
      if diagonal {
        relax(&mut d, x, y, 1, 1);
        relax(&mut d, x, y, -1, 1);
      }
    }
  }
  d
}

/// DistanceTransform[img] / [img, t] — each foreground pixel becomes its
/// Euclidean distance to the nearest background pixel (the image border
/// does not count as background). Foreground is luminance strictly above
/// t (default 0), evaluated on f32-snapped pixel values. When the image
/// has no background pixel at all, wolframscript returns all-1 values.
/// Exact non-machine thresholds (e.g. 1/2) trigger image-dependent
/// garbage in wolframscript and are deliberately given sane numeric
/// semantics here instead.
pub fn distance_transform_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unevaluated = || unevaluated("DistanceTransform", args);
  // `DistanceFunction -> f` picks the metric; the remaining arguments are
  // the image and the optional threshold.
  let mut metric = EdtMetric::Euclidean;
  let mut positional: Vec<Expr> = Vec::new();
  for arg in args {
    if let Expr::Rule {
      pattern,
      replacement,
    } = arg
      && matches!(pattern.as_ref(), Expr::Identifier(n) if n == "DistanceFunction")
    {
      let value = crate::evaluator::evaluate_expr_to_expr(replacement)
        .unwrap_or_else(|_| replacement.as_ref().clone());
      metric = match &value {
        Expr::Identifier(n) if n == "EuclideanDistance" => EdtMetric::Euclidean,
        Expr::Identifier(n) if n == "ManhattanDistance" => EdtMetric::Manhattan,
        Expr::Identifier(n) if n == "ChessboardDistance" => {
          EdtMetric::Chessboard
        }
        _ => return Ok(unevaluated()),
      };
    } else {
      positional.push(arg.clone());
    }
  }
  if positional.is_empty() || positional.len() > 2 {
    return Ok(unevaluated());
  }
  let args: &[Expr] = &positional;
  // Graphics are rasterized, like wolframscript does for any image argument.
  let coerced;
  let args: &[Expr] = if !matches!(&args[0], Expr::Image { .. })
    && let Some(img) = coerce_graphics_to_image(&args[0])
  {
    let mut v = args.to_vec();
    v[0] = img;
    coerced = v;
    &coerced
  } else {
    args
  };
  let Expr::Image {
    width,
    height,
    channels,
    ref data,
    ..
  } = args[0]
  else {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "DistanceTransform::imginv: Expecting an image or graphics instead of ",
      &args[0],
      ".",
    ));
    return Ok(unevaluated());
  };
  let t = if args.len() == 2 {
    if let Some(v) = crate::functions::math_ast::try_eval_to_f64(&args[1]) {
      v
    } else {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "DistanceTransform::rthres: The specified threshold value ",
        &args[1],
        " should represent a real number.",
      ));
      return Ok(unevaluated());
    }
  } else {
    0.0
  };

  let (w, h, ch) = (width as usize, height as usize, channels as usize);
  let n = w * h;
  // Foreground test on the f32-snapped luminance (channels 3/4 use the
  // 0.299/0.587/0.114 weights in f32 arithmetic; 2 channels are
  // gray+alpha). The threshold itself stays in f64.
  let luminance = |i: usize| -> f64 {
    let px = &data[i * ch..(i + 1) * ch];
    let l32 = if ch >= 3 {
      0.299f32 * px[0] as f32
        + 0.587f32 * px[1] as f32
        + 0.114f32 * px[2] as f32
    } else {
      px[0] as f32
    };
    l32 as f64
  };

  let mut cost: Vec<f64> = (0..n)
    .map(|i| if luminance(i) > t { EDT_FAR } else { 0.0 })
    .collect();
  if cost.iter().all(|&c| c > 0.0) {
    // No background pixel anywhere: wolframscript yields all-1 values.
    return Ok(Expr::Image {
      color_space: None,
      display_size: None,
      width,
      height,
      channels: 1,
      data: Arc::new(vec![1.0; n]),
      image_type: ImageType::Real32,
    });
  }

  if metric != EdtMetric::Euclidean {
    let dist = chamfer_distance(&cost, w, h, metric == EdtMetric::Chessboard);
    return Ok(Expr::Image {
      color_space: None,
      display_size: None,
      width,
      height,
      channels: 1,
      data: Arc::new(dist),
      image_type: ImageType::Real32,
    });
  }

  // Column pass then row pass over squared distances.
  let mut buf = vec![0.0f64; h.max(w)];
  let mut out = vec![0.0f64; n];
  for x in 0..w {
    let col: Vec<f64> = (0..h).map(|y| cost[y * w + x]).collect();
    edt_pass_1d(&col, &mut buf[..h]);
    for y in 0..h {
      out[y * w + x] = buf[y];
    }
  }
  for y in 0..h {
    let row: Vec<f64> = (0..w).map(|x| out[y * w + x]).collect();
    edt_pass_1d(&row, &mut buf[..w]);
    for x in 0..w {
      cost[y * w + x] = buf[x].sqrt();
    }
  }

  Ok(Expr::Image {
    color_space: None,
    display_size: None,
    width,
    height,
    channels: 1,
    data: Arc::new(cost),
    image_type: ImageType::Real32,
  })
}

/// Valid ColorCombine color-space names with their required channel count
/// (decoded from wolframscript: imgcstype for anything else).
const COLOR_COMBINE_SPACES: &[(&str, usize)] = &[
  ("Grayscale", 1),
  ("RGB", 3),
  ("HSB", 3),
  ("XYZ", 3),
  ("LAB", 3),
  ("LUV", 3),
  ("CMYK", 4),
];

/// ColorCombine[{img1, img2, ...}] / ColorCombine[imgs, colorspace] —
/// interleave the channels of the inputs into one multichannel image.
/// The colorspace argument only tags the result (no data conversion);
/// its validity is checked before the image list, and its channel count
/// must match the combined total. The result type is the highest input
/// type in the order Bit < Byte < Bit16 < Real32 < Real64.
pub fn color_combine_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unevaluated = || unevaluated("ColorCombine", args);

  let color_space: Option<(&'static str, usize)> = if args.len() == 2 {
    let found = match &args[1] {
      Expr::String(s) => COLOR_COMBINE_SPACES
        .iter()
        .find(|(name, _)| name == s)
        .copied(),
      _ => None,
    };
    if let Some(cs) = found {
      Some(cs)
    } else {
      let shown = match &args[1] {
        Expr::String(s) => s.clone(),
        e => expr_to_string(e),
      };
      crate::emit_message(&format!(
        "ColorCombine::imgcstype: {shown} is an invalid color space specification."
      ));
      return Ok(unevaluated());
    }
  } else {
    None
  };

  let invalid_list = || {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "ColorCombine::ccbinput: ",
      &args[0],
      " should be a list of images with the same image dimensions.",
    ));
  };
  let Expr::List(items) = &args[0] else {
    invalid_list();
    return Ok(unevaluated());
  };
  let mut inputs: Vec<(u32, u32, usize, &std::sync::Arc<Vec<f64>>, ImageType)> =
    Vec::with_capacity(items.len());
  for item in items {
    let Expr::Image {
      width,
      height,
      channels,
      data,
      image_type,
      ..
    } = item
    else {
      invalid_list();
      return Ok(unevaluated());
    };
    inputs.push((*width, *height, *channels as usize, data, *image_type));
  }
  let Some(&(w, h, ..)) = inputs.first() else {
    invalid_list();
    return Ok(unevaluated());
  };
  if inputs.iter().any(|&(iw, ih, ..)| iw != w || ih != h) {
    invalid_list();
    return Ok(unevaluated());
  }

  let total: usize = inputs.iter().map(|&(.., ch, _, _)| ch).sum();
  // One channel more than the space needs is an alpha channel.
  if let Some((name, want)) = color_space
    && total != want
    && total != want + 1
  {
    crate::emit_message(&format!(
      "ColorCombine::imgcsmis: The specified color space {name} and the number of channels {total} are not compatible."
    ));
    return Ok(unevaluated());
  }

  let type_rank = |t: ImageType| match t {
    ImageType::Bit => 0,
    ImageType::Byte => 1,
    ImageType::Bit16 => 2,
    ImageType::Real32 => 3,
    ImageType::Real64 => 4,
  };
  let image_type = inputs
    .iter()
    .map(|&(.., t)| t)
    .max_by_key(|&t| type_rank(t))
    .unwrap();

  // Pixel data is stored normalized to [0, 1] regardless of type, so the
  // channels interleave without rescaling. Real32 inputs are snapped to
  // f32 so their values keep single precision when the result is Real64
  // (wolframscript stores Real32 images as f32).
  let n = (w as usize) * (h as usize);
  let mut data = Vec::with_capacity(n * total);
  for i in 0..n {
    for &(.., ch, src, ty) in &inputs {
      for v in &src[i * ch..(i + 1) * ch] {
        data.push(if ty == ImageType::Real32 {
          (*v as f32) as f64
        } else {
          *v
        });
      }
    }
  }

  Ok(Expr::Image {
    color_space: color_space.map(|(name, _)| name),
    display_size: None,
    width: w,
    height: h,
    channels: total as u8,
    data: Arc::new(data),
    image_type,
  })
}

/// ColorSeparate[img] — return one single-channel image per channel
/// of the input. Grayscale images pass through unchanged (as a list
/// of one). The output images preserve the input's width, height, and
/// image type.
pub fn color_separate_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let Expr::Image {
    color_space: _,
    display_size: _,
    width,
    height,
    channels,
    data,
    image_type,
  } = &args[0]
  else {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "ColorSeparate::imginv: Expecting an image or graphics instead of ",
      &args[0],
      ".",
    ));
    return Ok(unevaluated("ColorSeparate", args));
  };
  let ch = *channels as usize;
  let n = (*width as usize) * (*height as usize);
  let mut images = Vec::with_capacity(ch);
  for c_idx in 0..ch {
    let channel_data: Vec<f64> = (0..n).map(|i| data[i * ch + c_idx]).collect();
    images.push(Expr::Image {
      color_space: None,
      display_size: None,
      width: *width,
      height: *height,
      channels: 1,
      data: Arc::new(channel_data),
      image_type: *image_type,
    });
  }
  Ok(Expr::List(images.into()))
}

/// ColorQuantize[img, n] — color quantization stub. Real quantization is
/// not implemented yet; this stub matches wolframscript's imginv warning
/// when the first arg is not an image.
pub fn color_quantize_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if !matches!(&args[0], Expr::Image { .. }) {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "ColorQuantize::imginv: Expecting an image or graphics instead of ",
      &args[0],
      ".",
    ));
  }
  Ok(unevaluated("ColorQuantize", args))
}

/// Threshold[data]            replaces values with |x| ≤ 10^-10 by zero.
/// Threshold[data, t]         uses t as the threshold.
/// Lists of arbitrary nesting depth are walked recursively. Real values
/// emit a Real 0.; everything else emits an Integer 0, matching
/// wolframscript. Non-numeric leaves trigger Threshold::nlist and the
/// call is returned unevaluated.
pub fn threshold_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unevaluated = || unevaluated("Threshold", args);
  let is_array_like = matches!(
    &args[0],
    Expr::Image { .. } | Expr::List(_) | Expr::FunctionCall { .. }
  );
  if !is_array_like {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "Threshold::wlist: Argument ",
      &args[0],
      " should be one of rectangular array of any depth, image, sound or sampled sound list.",
    ));
    return Ok(unevaluated());
  }
  // An image or a volume thresholds its values and keeps its kind.
  if let Some((dims, vals, opts)) = image3d_scalar_volume(&args[0]) {
    let volume = image3d_from_volume(dims, &vals, Vec::new());
    let Expr::FunctionCall { args: vargs, .. } = &volume else {
      return Ok(unevaluated());
    };
    let mut targs = args.to_vec();
    targs[0] = vargs[0].clone();
    let thresholded = threshold_ast(&targs)?;
    if !matches!(&thresholded, Expr::List(_)) {
      return Ok(unevaluated());
    }
    let mut out = vec![thresholded];
    out.extend(opts);
    return Ok(call("Image3D", out));
  }
  if matches!(&args[0], Expr::Image { .. }) {
    let data = crate::evaluator::evaluate_function_call_ast(
      "ImageData",
      std::slice::from_ref(&args[0]),
    )?;
    let mut targs = args.to_vec();
    targs[0] = data;
    let thresholded = threshold_ast(&targs)?;
    if !matches!(&thresholded, Expr::List(_)) {
      return Ok(unevaluated());
    }
    return crate::evaluator::evaluate_function_call_ast(
      "Image",
      &[thresholded],
    );
  }
  let Expr::List(_) = &args[0] else {
    return Ok(unevaluated());
  };
  // Default threshold is 10^-10 with the "Hard" method. A second argument may
  // be a bare numeric threshold (Hard) or a method spec
  // {"Hard"|"Soft"|"PiecewiseGarrote", delta}. The "Firm" method and any
  // unknown spec are left unevaluated. The threshold value must be numeric.
  let (method, threshold): (ThreshMethod, Expr) = if args.len() == 2 {
    if let Expr::List(spec) = &args[1] {
      let number =
        |e: &Expr| crate::functions::math_ast::try_eval_to_f64(e).is_some();
      if matches!(spec.len(), 2 | 3)
        && let Expr::String(name) = &spec[0]
        && number(&spec[1])
        && (spec.len() == 2
          || (matches!(name.as_str(), "Firm" | "SmoothGarrote")
            && number(&spec[2])))
      {
        let parameter = spec
          .get(2)
          .and_then(crate::functions::math_ast::try_eval_to_f64);
        let m = match name.as_str() {
          "Hard" => ThreshMethod::Hard,
          "Firm" => ThreshMethod::Firm(parameter),
          "Soft" => ThreshMethod::Soft,
          "PiecewiseGarrote" => ThreshMethod::Garrote,
          "Hyperbola" => ThreshMethod::Hyperbola,
          "SmoothGarrote" => {
            ThreshMethod::SmoothGarrote(parameter.unwrap_or(1.0))
          }
          _ => {
            crate::emit_message(&format!(
              "Threshold::method: Method \"{name}\" is not a valid method."
            ));
            return Ok(unevaluated());
          }
        };
        (m, spec[1].clone())
      } else {
        return Ok(unevaluated());
      }
    } else if crate::functions::math_ast::try_eval_to_f64(&args[1]).is_some() {
      (ThreshMethod::Hard, args[1].clone())
    } else {
      return Ok(unevaluated());
    }
  } else {
    (
      ThreshMethod::Hard,
      call(
        "Rational",
        vec![Expr::Integer(1), Expr::Integer(10_000_000_000)],
      ),
    )
  };
  // When the data array contains any inexact value (Real/BigFloat), the whole
  // result is real-valued: every surviving leaf and every introduced zero is
  // converted to a machine Real, matching wolframscript. An all-exact array
  // (Integers/Rationals) keeps its exact leaves.
  //
  // The threshold also influences the result type for every method except bare
  // "Hard" (which just selects the original leaf and never combines it with the
  // threshold, so it stays exact). For the others — Firm included — wolframscript
  // promotes the whole array to machine reals when the threshold is inexact OR
  // an Integer; only a non-integer Rational threshold (e.g. 3/2) keeps the
  // result exact. (`4/2` reduces to the Integer 2 before reaching here.)
  fn contains_inexact(e: &Expr) -> bool {
    match e {
      Expr::Real(_) | Expr::BigFloat(_, _) => true,
      Expr::List(items) => items.iter().any(contains_inexact),
      _ => false,
    }
  }
  let threshold_promotes = !matches!(method, ThreshMethod::Hard)
    && (contains_inexact(&threshold) || matches!(threshold, Expr::Integer(_)));
  let promote_to_real = contains_inexact(&args[0]) || threshold_promotes;
  // Walk the array recursively. A non-list, non-numeric leaf triggers
  // the Threshold::nlist message and aborts.
  fn apply(
    data: &Expr,
    t: &Expr,
    promote: bool,
    method: ThreshMethod,
  ) -> Option<Expr> {
    match data {
      Expr::List(items) => {
        if items.is_empty() {
          // Empty list at the top level was already rejected; nested
          // empty lists round-trip unchanged.
          return Some(Expr::List(items.clone()));
        }
        let mut out = Vec::with_capacity(items.len());
        for item in items {
          out.push(apply(item, t, promote, method)?);
        }
        Some(Expr::List(out.into()))
      }
      x if crate::functions::math_ast::try_eval_to_f64(x).is_some() => {
        if promote {
          // Machine-real result: compute directly in f64 so the rounding
          // matches wolframscript's machine arithmetic exactly (a symbolic
          // reduction back to f64 can drift in the last ULP).
          let f = threshold_one_method_f64(x, t, method);
          // Normalize -0.0 → 0.0 so it prints as `0.` like wolframscript.
          Some(Expr::Real(if f == 0.0 { 0.0 } else { f }))
        } else {
          Some(threshold_one_method(x, t, method))
        }
      }
      _ => None,
    }
  }
  // Empty top-level list is an error, matching wolframscript's nlist.
  if let Expr::List(top) = &args[0]
    && top.is_empty()
  {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "Threshold::nlist: Argument ",
      &args[0],
      " is not a nonempty list or rectangular array of numeric quantities.",
    ));
    return Ok(unevaluated());
  }
  if let Some(result) = apply(&args[0], &threshold, promote_to_real, method) {
    Ok(result)
  } else {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "Threshold::nlist: Argument ",
      &args[0],
      " is not a nonempty list or rectangular array of numeric quantities.",
    ));
    Ok(unevaluated())
  }
}

/// Thresholding method for `Threshold[data, {method, delta}]`.
#[derive(Clone, Copy)]
enum ThreshMethod {
  /// Keep x when |x| > delta, else 0 (the default).
  Hard,
  /// `Firm[delta]` with a single cutoff is identical to `Hard` (the firm
  /// transition region only exists with a two-value spec, which Wolfram
  /// rejects here). With the parameter `p` the values rise from 0 at the
  /// cutoff `delta` to themselves at `(p + 1) delta`.
  Firm(Option<f64>),
  /// Sign[x] * Max[|x| - delta, 0].
  Soft,
  /// Non-negative garrote: x - delta^2 / x when |x| > delta, else 0.
  Garrote,
  /// Garrote hyperbola: Sign[x] * Sqrt[x^2 - delta^2] when |x| > delta, else 0.
  Hyperbola,
  /// Smooth garrote: x^(2 p + 1) / (x^(2 p) + delta^(2 p)) for all x.
  SmoothGarrote(f64),
}

/// Apply a single thresholding method to one numeric leaf. "Hard"/"Firm"
/// preserve the leaf's exact/inexact kind via `threshold_one`. The remaining
/// methods build the defining expression and let the evaluator reduce it, so
/// exact inputs stay exact (e.g. `Threshold[{2}, {"Hyperbola", 3/2}]` →
/// `Sqrt[7]/2`) and inexact inputs reduce to a machine real — matching
/// wolframscript. The caller (`apply`) handles real-promotion of the array.
fn threshold_one_method(x: &Expr, t: &Expr, method: ThreshMethod) -> Expr {
  // Helper constructors for the symbolic forms.
  let pow = |b: Expr, e: i128| pow(b, Expr::Integer(e));
  let abs_x = call1("Abs", x.clone());
  let expr = match method {
    ThreshMethod::Hard | ThreshMethod::Firm(None) => {
      return threshold_one(x, t);
    }
    ThreshMethod::Firm(Some(_)) => {
      return Expr::Real(threshold_one_method_f64(x, t, method));
    }
    ThreshMethod::SmoothGarrote(p) if p != 1.0 => {
      return Expr::Real(threshold_one_method_f64(x, t, method));
    }
    // Sign[x] * Max[|x| - t, 0]
    ThreshMethod::Soft => times(vec![
      call1("Sign", x.clone()),
      call(
        "Max",
        vec![plus(vec![abs_x, neg(t.clone())]), Expr::Integer(0)],
      ),
    ]),
    // If[|x| > t, x - t^2/x, 0]
    ThreshMethod::Garrote => call(
      "If",
      vec![
        call("Greater", vec![abs_x, t.clone()]),
        plus(vec![
          x.clone(),
          times(vec![
            Expr::Integer(-1),
            pow(t.clone(), 2),
            pow(x.clone(), -1),
          ]),
        ]),
        Expr::Integer(0),
      ],
    ),
    // If[|x| > t, Sign[x] * Sqrt[x^2 - t^2], 0]
    ThreshMethod::Hyperbola => call(
      "If",
      vec![
        call("Greater", vec![abs_x, t.clone()]),
        times(vec![
          call1("Sign", x.clone()),
          call(
            "Sqrt",
            vec![plus(vec![
              pow(x.clone(), 2),
              times(vec![Expr::Integer(-1), pow(t.clone(), 2)]),
            ])],
          ),
        ]),
        Expr::Integer(0),
      ],
    ),
    // x^3 / (x^2 + t^2)
    ThreshMethod::SmoothGarrote(_) => times(vec![
      pow(x.clone(), 3),
      pow(plus(vec![pow(x.clone(), 2), pow(t.clone(), 2)]), -1),
    ]),
  };
  crate::evaluator::evaluate_expr_to_expr(&expr).unwrap_or(expr)
}

/// Machine-real version of `threshold_one_method`, used when the result is
/// promoted to reals. Computing in f64 directly (rather than reducing the
/// symbolic form back to f64) matches wolframscript's machine arithmetic in
/// the last ULP.
fn threshold_one_method_f64(x: &Expr, t: &Expr, method: ThreshMethod) -> f64 {
  let xf = crate::functions::math_ast::try_eval_to_f64(x).unwrap_or(0.0);
  let tf = crate::functions::math_ast::try_eval_to_f64(t).unwrap_or(0.0);
  match method {
    ThreshMethod::Firm(Some(p)) if xf.abs() < (p + 1.0) * tf => {
      xf.signum() * ((p + 1.0) / p * (xf.abs() - tf)).max(0.0)
    }
    ThreshMethod::Hard | ThreshMethod::Firm(_) => {
      if xf.abs() > tf {
        xf
      } else {
        0.0
      }
    }
    ThreshMethod::Soft => xf.signum() * (xf.abs() - tf).max(0.0),
    ThreshMethod::Garrote => {
      if xf.abs() > tf {
        xf - tf * tf / xf
      } else {
        0.0
      }
    }
    ThreshMethod::Hyperbola => {
      if xf.abs() > tf {
        xf.signum() * (xf * xf - tf * tf).sqrt()
      } else {
        0.0
      }
    }
    ThreshMethod::SmoothGarrote(1.0) => xf * xf * xf / (xf * xf + tf * tf),
    ThreshMethod::SmoothGarrote(p) => {
      let power = (xf * xf).powf(p);
      xf * power / (power + (tf * tf).powf(p))
    }
  }
}

/// Returns x if |x| > t, else a zero of the same kind (Real 0. if x is a
/// Real, otherwise Integer 0).
fn threshold_one(x: &Expr, t: &Expr) -> Expr {
  let zero = if matches!(x, Expr::Real(_)) {
    Expr::Real(0.0)
  } else {
    Expr::Integer(0)
  };
  // Prefer exact comparison when both sides are Integer/Rational so that
  // boundary cases like Threshold[{1/2}, 1/2] don't depend on f64 rounding.
  if let (Some((xn, xd)), Some((tn, td))) = (as_rational(x), as_rational(t)) {
    // |xn/xd| <= tn/td  ⇔  |xn| * td <= tn * xd  (all positive denominators)
    let left = (xn.abs() as i128).checked_mul(td as i128);
    let right = (tn.abs() as i128).checked_mul(xd as i128);
    if let (Some(l), Some(r)) = (left, right)
      && l <= r
    {
      return zero;
    }
    if left.is_none() || right.is_none() {
      // Fall through to f64 path on overflow.
    } else {
      return x.clone();
    }
  }
  let xf = crate::functions::math_ast::try_eval_to_f64(x).unwrap_or(0.0);
  let tf = crate::functions::math_ast::try_eval_to_f64(t).unwrap_or(0.0);
  if xf.abs() <= tf { zero } else { x.clone() }
}

/// Return (numerator, denominator) for an Integer or Rational, normalized
/// so the denominator is positive. Real values return None.
fn as_rational(e: &Expr) -> Option<(i64, i64)> {
  match e {
    Expr::Integer(n) => i64::try_from(*n).ok().map(|n| (n, 1)),
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      if let (Expr::Integer(p), Expr::Integer(q)) = (&args[0], &args[1]) {
        let p = i64::try_from(*p).ok()?;
        let q = i64::try_from(*q).ok()?;
        if q == 0 {
          return None;
        }
        if q < 0 { Some((-p, -q)) } else { Some((p, q)) }
      } else {
        None
      }
    }
    _ => None,
  }
}

/// One axis of an ImagePartition size spec.
enum PartitionAxisMode {
  /// Plain size `n`: top-left anchored grid, only complete blocks kept.
  Full(usize),
  /// `{n}` form: centered grid, partial edge blocks are kept (clipped).
  Clipped(usize),
}

/// A positive block size / offset component: numeric, floored, >= 1.
fn partition_positive_int(e: &Expr) -> Option<usize> {
  let v = crate::functions::math_ast::try_eval_to_f64(e)?;
  if !v.is_finite() {
    return None;
  }
  let f = v.floor();
  if f >= 1.0 && f <= u32::MAX as f64 {
    Some(f as usize)
  } else {
    None
  }
}

/// A block size / offset component along one axis of length `dim` pixels:
/// a plain number (floored, >= 1) or `Scaled[s]`, a fraction of `dim`
/// (rounded, >= 1).
fn partition_size_value(e: &Expr, dim: usize) -> Option<usize> {
  if let Expr::FunctionCall { name, args } = e
    && name == "Scaled"
    && args.len() == 1
  {
    let s = crate::functions::math_ast::try_eval_to_f64(&args[0])?;
    if !s.is_finite() {
      return None;
    }
    let px = (s * dim as f64).round();
    return if px >= 1.0 && px <= u32::MAX as f64 {
      Some(px as usize)
    } else {
      None
    };
  }
  partition_positive_int(e)
}

/// Parse one element of a two-element size spec: `n`, `{n}`, `Scaled[s]` or
/// `{Scaled[s]}`, against an axis of length `dim` pixels.
fn partition_size_elem(e: &Expr, dim: usize) -> Option<PartitionAxisMode> {
  match e {
    Expr::List(items) if items.len() == 1 => {
      partition_size_value(&items[0], dim).map(PartitionAxisMode::Clipped)
    }
    Expr::List(_) => None,
    _ => partition_size_value(e, dim).map(PartitionAxisMode::Full),
  }
}

/// Parse the full size spec (2nd argument) into per-axis (x, y) modes.
/// `width`/`height` are the image's pixel dimensions, needed to resolve a
/// `Scaled[s]` fraction into a pixel count on each axis.
fn partition_size_spec(
  spec: &Expr,
  width: usize,
  height: usize,
) -> Option<(PartitionAxisMode, PartitionAxisMode)> {
  match spec {
    Expr::List(items) if items.len() == 1 => {
      // {s} (and {{s}}) apply the clipped mode to both axes.
      let inner = match &items[0] {
        Expr::List(inner) if inner.len() == 1 => &inner[0],
        Expr::List(_) => return None,
        e => e,
      };
      let nx = partition_size_value(inner, width)?;
      let ny = partition_size_value(inner, height)?;
      Some((
        PartitionAxisMode::Clipped(nx),
        PartitionAxisMode::Clipped(ny),
      ))
    }
    Expr::List(items) if items.len() == 2 => Some((
      partition_size_elem(&items[0], width)?,
      partition_size_elem(&items[1], height)?,
    )),
    Expr::List(_) => None,
    e => {
      let nx = partition_size_value(e, width)?;
      let ny = partition_size_value(e, height)?;
      Some((PartitionAxisMode::Full(nx), PartitionAxisMode::Full(ny)))
    }
  }
}

/// Block positions along one axis as (start, length), top/left to
/// bottom/right, already clipped to the image extent.
fn partition_axis_blocks(
  dim: usize,
  mode: &PartitionAxisMode,
  step: usize,
) -> Vec<(usize, usize)> {
  match *mode {
    PartitionAxisMode::Full(w) => {
      let w = w.min(dim);
      let mut blocks = Vec::new();
      let mut x = 0;
      while x + w <= dim {
        blocks.push((x, w));
        x += step;
      }
      blocks
    }
    PartitionAxisMode::Clipped(w) => {
      // A grid of ceil(dim/step) blocks is centered on the image (odd
      // overhang goes to the leading edge); the kept blocks are every grid
      // position whose center lies within the closed image interval,
      // clipped to the image extent.
      let n = dim.div_ceil(step);
      let span = w + (n - 1) * step;
      let overhang = span.saturating_sub(dim) as i64;
      let (w_i, step_i) = (w as i64, step as i64);
      let mut x = -((overhang + 1) / 2);
      while 2 * (x - step_i) + w_i >= 0 {
        x -= step_i;
      }
      let mut blocks = Vec::new();
      while 2 * x + w_i <= 2 * dim as i64 {
        let start = x.max(0) as usize;
        let end = ((x + w_i) as usize).min(dim);
        if end > start {
          blocks.push((start, end - start));
        }
        x += step_i;
      }
      blocks
    }
  }
}

/// ImagePartition[img, s], [img, {w, h}], [img, sizes, offsets].
/// Size components are `n` (complete blocks only), `{n}` (centered grid
/// keeping clipped partial blocks), or either wrapped in `Scaled[s]` to give
/// a size that is a fraction `s` of that axis's pixel dimension; sizes and
/// offsets are floored, offsets clamped to >= 1. Decoded from wolframscript
/// probes.
pub fn image_partition_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unevaluated = || unevaluated("ImagePartition", args);
  let Expr::Image {
    color_space,
    display_size: _,
    width,
    height,
    channels,
    ref data,
    image_type,
  } = args[0]
  else {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "ImagePartition::imginv: Expecting an image or graphics instead of ",
      &args[0],
      ".",
    ));
    return Ok(unevaluated());
  };

  let Some((mode_x, mode_y)) =
    partition_size_spec(&args[1], width as usize, height as usize)
  else {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "ImagePartition::arg2: ",
      &args[1],
      " is not a valid size specification for image partitions.",
    ));
    return Ok(unevaluated());
  };

  let (dx, dy) = if args.len() == 3 {
    let invalid = |shown: &str| {
      crate::emit_message(&format!(
        "ImagePartition::arg3: {shown} is not a positive number or a pair of positive numbers."
      ));
    };
    // Positivity is checked on the raw value; the effective step is
    // max(1, floor(d)). Invalid scalars are shown normalized to a pair.
    let step_of = |e: &Expr| -> Option<usize> {
      let v = crate::functions::math_ast::try_eval_to_f64(e)?;
      if v > 0.0 {
        Some((v.floor() as usize).max(1))
      } else {
        None
      }
    };
    match &args[2] {
      Expr::List(items) if items.len() == 2 => {
        if let (Some(a), Some(b)) = (step_of(&items[0]), step_of(&items[1])) {
          (a, b)
        } else {
          invalid(&expr_to_string(&args[2]));
          return Ok(unevaluated());
        }
      }
      Expr::List(_) => {
        invalid(&expr_to_string(&args[2]));
        return Ok(unevaluated());
      }
      e => {
        if let Some(d) = step_of(e) {
          (d, d)
        } else {
          let shown = expr_to_string(e);
          invalid(&format!("{{{shown}, {shown}}}"));
          return Ok(unevaluated());
        }
      }
    }
  } else {
    // Default offsets are the (floored) block sizes.
    let size = |m: &PartitionAxisMode| match *m {
      PartitionAxisMode::Full(n) | PartitionAxisMode::Clipped(n) => n,
    };
    (size(&mode_x), size(&mode_y))
  };

  let (w, h, ch) = (width as usize, height as usize, channels as usize);
  let cols = partition_axis_blocks(w, &mode_x, dx);
  let rows = partition_axis_blocks(h, &mode_y, dy);

  let grid: Vec<Expr> = rows
    .iter()
    .map(|&(y0, bh)| {
      Expr::List(
        cols
          .iter()
          .map(|&(x0, bw)| {
            let mut block = Vec::with_capacity(bw * bh * ch);
            for y in y0..y0 + bh {
              let base = (y * w + x0) * ch;
              block.extend_from_slice(&data[base..base + bw * ch]);
            }
            Expr::Image {
              color_space,
              display_size: None,
              width: bw as u32,
              height: bh as u32,
              channels,
              data: Arc::new(block),
              image_type,
            }
          })
          .collect::<Vec<_>>()
          .into(),
      )
    })
    .collect();
  Ok(Expr::List(grid.into()))
}

pub fn image_take_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  // ImageTake[image3d, slices, rows, cols] (and the shorter forms) takes
  // the given slices, rows and columns of the voxel array with the same
  // sequence specifications Take uses (All, n, -n, {n}, {m, n}, …).
  if let Expr::FunctionCall { name, args: img } = &args[0]
    && name == "Image3D"
    && !img.is_empty()
    && (2..=4).contains(&args.len())
  {
    let mut take_args = vec![img[0].clone()];
    take_args.extend(args[1..].iter().cloned());
    let taken =
      crate::evaluator::evaluate_function_call_ast("Take", &take_args)?;
    if matches!(&taken, Expr::FunctionCall { name, .. } if name == "Take") {
      return Ok(unevaluated("ImageTake", args));
    }
    let mut new_img = vec![taken];
    new_img.extend(img[1..].iter().cloned());
    return crate::evaluator::evaluate_function_call_ast("Image3D", &new_img);
  }
  if args.len() == 4 {
    crate::emit_message(
      "ImageTake::argt: ImageTake called with 4 arguments; 2 or 3 arguments are expected.",
    );
    return Ok(unevaluated("ImageTake", args));
  }
  if args.len() < 2 || args.len() > 3 {
    return Err(InterpreterError::EvaluationError(
      "ImageTake expects 2 or 3 arguments".into(),
    ));
  }

  if let Expr::Image {
    color_space,
    display_size: _,
    width,
    height,
    channels,
    data,
    image_type,
  } = &args[0]
  {
    let w = *width as usize;
    let h = *height as usize;
    let ch = *channels as usize;

    let (r1, r2) = parse_take_range(&args[1], h)?;
    let (c1, c2) = if args.len() == 3 {
      parse_take_range(&args[2], w)?
    } else {
      (0, w)
    };

    if r1 >= r2 || c1 >= c2 {
      return Err(InterpreterError::EvaluationError(
        "ImageTake: invalid range".into(),
      ));
    }

    let new_h = r2 - r1;
    let new_w = c2 - c1;
    let mut new_data = Vec::with_capacity(new_h * new_w * ch);

    for y in r1..r2 {
      for x in c1..c2 {
        let base = (y * w + x) * ch;
        for c in 0..ch {
          new_data.push(data[base + c]);
        }
      }
    }

    Ok(Expr::Image {
      color_space: *color_space,
      display_size: None,
      width: new_w as u32,
      height: new_h as u32,
      channels: *channels,
      data: Arc::new(new_data),
      image_type: *image_type,
    })
  } else {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "ImageTake::imginv: Expecting an image or graphics instead of ",
      &args[0],
      ".",
    ));
    Ok(unevaluated("ImageTake", args))
  }
}

/// Resolve a 1-indexed position (positive or negative) to a 0-indexed
/// offset within `total`. Negative values count from the end.
fn resolve_take_index(
  e: &Expr,
  total: usize,
) -> Result<usize, InterpreterError> {
  let n: i128 = match e {
    Expr::Integer(i) => *i,
    _ => expr_to_f64(e)? as i128,
  };
  if n > 0 {
    Ok(((n as usize) - 1).min(total.saturating_sub(1)))
  } else if n < 0 {
    let abs = (-n) as usize;
    if abs > total { Ok(0) } else { Ok(total - abs) }
  } else {
    Err(InterpreterError::EvaluationError(
      "ImageTake: index 0 is not valid".into(),
    ))
  }
}

/// Parse one axis of an ImageTake spec into a 0-indexed `[lo, hi)` range.
/// Supports: `All`, integer (first/last n), `{i}` (single row), `{i, j}`.
fn parse_take_range(
  spec: &Expr,
  total: usize,
) -> Result<(usize, usize), InterpreterError> {
  match spec {
    Expr::Identifier(s) if s == "All" => Ok((0, total)),
    Expr::Integer(n) => {
      let n = *n;
      if n >= 0 {
        Ok((0, (n as usize).min(total)))
      } else {
        let abs = (-n) as usize;
        Ok((total.saturating_sub(abs), total))
      }
    }
    Expr::List(items) if items.len() == 1 => {
      let idx = resolve_take_index(&items[0], total)?;
      Ok((idx, idx + 1))
    }
    Expr::List(items) if items.len() == 2 => {
      let lo = resolve_take_index(&items[0], total)?;
      let hi = resolve_take_index(&items[1], total)? + 1;
      Ok((lo, hi))
    }
    _ => Err(InterpreterError::EvaluationError(
      "ImageTake: range must be n, {i}, {i, j}, or All".into(),
    )),
  }
}

// ─── ImageCollage ─────────────────────────────────────────────────────────

/// Rectangle for collage layout
struct LayoutRect {
  x: f64,
  y: f64,
  w: f64,
  h: f64,
}

/// Lay out weighted items in rows on a canvas.
///
/// Chooses the number of rows so that cells are as square as possible,
/// distributes items across rows to balance total weight per row,
/// then assigns widths proportional to weight within each row.
/// Returns (item_index, rectangle) pairs.
fn layout_rows(
  items: &[(usize, f64)],
  canvas_w: f64,
  canvas_h: f64,
) -> Vec<(usize, LayoutRect)> {
  let n = items.len();
  if n == 0 {
    return vec![];
  }
  if n == 1 {
    return vec![(
      items[0].0,
      LayoutRect {
        x: 0.0,
        y: 0.0,
        w: canvas_w,
        h: canvas_h,
      },
    )];
  }

  // Choose number of rows so cells are closest to square.
  // For n items on a W×H canvas with r rows, each cell is roughly
  // (W * r / n) wide and (H / r) tall.  Aspect ratio = W·r² / (n·H).
  // Setting that to 1 gives r = sqrt(n · H / W).
  let r_ideal = (n as f64 * canvas_h / canvas_w).sqrt();
  let num_rows = r_ideal.round().max(1.0) as usize;
  let num_rows = num_rows.min(n); // can't have more rows than items

  // Distribute items across rows as evenly as possible.
  // base = items per row, remainder rows get one extra.
  let base = n / num_rows;
  let remainder = n % num_rows;
  let mut rows: Vec<&[(usize, f64)]> = Vec::with_capacity(num_rows);
  let mut offset = 0;
  for r in 0..num_rows {
    let count = base + usize::from(r < remainder);
    rows.push(&items[offset..offset + count]);
    offset += count;
  }

  // Assign each row equal height, then within each row
  // assign widths proportional to weight.
  let row_h = canvas_h / num_rows as f64;
  let mut result = Vec::with_capacity(n);
  let mut y = 0.0;

  for row_items in &rows {
    let row_weight: f64 = row_items.iter().map(|(_, w)| w).sum();
    let mut x = 0.0;
    for (i, &(idx, w)) in row_items.iter().enumerate() {
      let cell_w = if i == row_items.len() - 1 {
        // Last item in row: fill remaining width to avoid rounding gaps
        canvas_w - x
      } else {
        (w / row_weight) * canvas_w
      };
      result.push((
        idx,
        LayoutRect {
          x,
          y,
          w: cell_w,
          h: row_h,
        },
      ));
      x += cell_w;
    }
    y += row_h;
  }

  result
}

/// Extract an (image, weight) pair from an expression.
/// Handles: Image (weight=1), w*Image, Image*w, {Image, w}
fn extract_image_weight(
  expr: &Expr,
) -> Option<(u32, u32, u8, &std::sync::Arc<Vec<f64>>, &ImageType, f64)> {
  // Direct image → weight 1.0
  if let Expr::Image {
    color_space: _,
    display_size: _,
    width,
    height,
    channels,
    data,
    image_type,
  } = expr
  {
    return Some((*width, *height, *channels, data, image_type, 1.0));
  }

  // w * Image or Image * w
  if let Expr::BinaryOp {
    op: BinaryOperator::Times,
    left,
    right,
  } = expr
  {
    if let Some(w) = crate::functions::math_ast::try_eval_to_f64(left)
      && let Expr::Image {
        color_space: _,
        display_size: _,
        width,
        height,
        channels,
        data,
        image_type,
      } = right.as_ref()
    {
      return Some((*width, *height, *channels, data, image_type, w));
    }
    if let Some(w) = crate::functions::math_ast::try_eval_to_f64(right)
      && let Expr::Image {
        color_space: _,
        display_size: _,
        width,
        height,
        channels,
        data,
        image_type,
      } = left.as_ref()
    {
      return Some((*width, *height, *channels, data, image_type, w));
    }
  }

  // Times[w, Image] as FunctionCall
  if let Expr::FunctionCall { name, args } = expr
    && name == "Times"
    && args.len() == 2
  {
    if let Some(w) = crate::functions::math_ast::try_eval_to_f64(&args[0])
      && let Expr::Image {
        color_space: _,
        display_size: _,
        width,
        height,
        channels,
        data,
        image_type,
      } = &args[1]
    {
      return Some((*width, *height, *channels, data, image_type, w));
    }
    if let Some(w) = crate::functions::math_ast::try_eval_to_f64(&args[1])
      && let Expr::Image {
        color_space: _,
        display_size: _,
        width,
        height,
        channels,
        data,
        image_type,
      } = &args[0]
    {
      return Some((*width, *height, *channels, data, image_type, w));
    }
  }

  None
}

/// Fast path for ImageCollage when every entry is an Image with the
/// same shape and type. Lays them out in a near-square grid using
/// cols = ceil(sqrt(n)), rows = ceil(n/cols). The output has the same
/// channels and image_type as the inputs. Empty cells (when n is not
/// a perfect rectangle) stay as the buffer's default (0).
fn try_collage_same_shape(items: &[Expr]) -> Option<Expr> {
  if items.is_empty() {
    return None;
  }
  let (cw, ch_count, ch_first, image_type) = match &items[0] {
    Expr::Image {
      width,
      height,
      channels,
      image_type,
      ..
    } => (*width, *height, *channels, *image_type),
    _ => return None,
  };
  for it in items {
    let Expr::Image {
      width,
      height,
      channels,
      image_type: t,
      ..
    } = it
    else {
      return None;
    };
    if *width != cw
      || *height != ch_count
      || *channels != ch_first
      || *t != image_type
    {
      return None;
    }
  }

  let n = items.len();
  let cols = (n as f64).sqrt().ceil() as usize;
  let rows = n.div_ceil(cols);
  let cell_w = cw as usize;
  let cell_h = ch_count as usize;
  let c = ch_first as usize;
  let out_w = cols * cell_w;
  let out_h = rows * cell_h;
  let mut out = vec![0.0_f64; out_w * out_h * c];

  for (i, item) in items.iter().enumerate() {
    let Expr::Image { data, .. } = item else {
      return None;
    };
    let r = i / cols;
    let col = i % cols;
    for y in 0..cell_h {
      for x in 0..cell_w {
        let src = (y * cell_w + x) * c;
        let dst = ((r * cell_h + y) * out_w + col * cell_w + x) * c;
        for k in 0..c {
          out[dst + k] = data[src + k];
        }
      }
    }
  }

  Some(Expr::Image {
    color_space: None,
    display_size: None,
    width: out_w as u32,
    height: out_h as u32,
    channels: ch_first,
    data: Arc::new(out),
    image_type,
  })
}

/// ImageCollage[{img1, img2, ...}] — create a collage from images.
/// ImageCollage[{w1*img1, w2*img2, ...}] — weighted collage.
/// ImageCollage[{{img1, w1}, ...}] — paired format.
/// Optional fitting argument: "Fill", "Fit", "Stretch".
/// Optional size argument: width or {width, height}.
/// Rewrite ImageCollage's weighted first-argument forms into the
/// `{{image, weight}, …}` pair list: `{w1, w2, …} -> {img1, img2, …}`,
/// `w -> {img1, …}` (one weight for all), `{w1 -> img1, …}` and
/// `<|img1 -> w1, …|>`. A `Scaled[s]` weight is s times the image's own
/// pixel area. Returns None when the argument is not one of these forms.
fn image_collage_weighted_pairs(arg: &Expr) -> Option<Expr> {
  let area = |img: &Expr| match img {
    Expr::Image { width, height, .. } => Some(*width as f64 * *height as f64),
    _ => None,
  };
  // One weight for one image: a number or Scaled[number]
  let weight = |w: &Expr, img: &Expr| -> Option<Expr> {
    let value = match w {
      Expr::FunctionCall { name, args }
        if name == "Scaled" && args.len() == 1 =>
      {
        crate::functions::math_ast::try_eval_to_f64(&args[0])? * area(img)?
      }
      other => {
        area(img)?;
        crate::functions::math_ast::try_eval_to_f64(other)?
      }
    };
    Some(Expr::List(vec![img.clone(), Expr::Real(value)].into()))
  };
  let pairs: Option<Vec<Expr>> = match arg {
    Expr::Rule {
      pattern,
      replacement,
    } => {
      let Expr::List(images) = replacement.as_ref() else {
        return None;
      };
      // Scaled[{s1, s2, …}] spreads over the images like a weight list
      let weights: Vec<Expr> = match pattern.as_ref() {
        Expr::List(ws) => ws.to_vec(),
        Expr::FunctionCall { name, args }
          if name == "Scaled" && args.len() == 1 =>
        {
          match &args[0] {
            Expr::List(ss) => ss
              .iter()
              .map(|s| crate::helpers::call("Scaled", vec![s.clone()]))
              .collect(),
            _ => vec![pattern.as_ref().clone(); images.len()],
          }
        }
        single => vec![single.clone(); images.len()],
      };
      if weights.len() != images.len() {
        return None;
      }
      weights
        .iter()
        .zip(images.iter())
        .map(|(w, i)| weight(w, i))
        .collect()
    }
    Expr::List(items)
      if !items.is_empty()
        && items.iter().all(|it| matches!(it, Expr::Rule { .. })) =>
    {
      items
        .iter()
        .map(|it| match it {
          Expr::Rule {
            pattern,
            replacement,
          } => weight(pattern, replacement),
          _ => None,
        })
        .collect()
    }
    Expr::Association(entries) if !entries.is_empty() => {
      entries.iter().map(|(img, w)| weight(w, img)).collect()
    }
    _ => None,
  };
  pairs.map(|p| Expr::List(p.into()))
}

pub fn image_collage_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if let Some(first) = args.first()
    && let Some(pairs) = image_collage_weighted_pairs(first)
  {
    let mut new_args = args.to_vec();
    new_args[0] = pairs;
    return image_collage_ast(&new_args);
  }
  if args.is_empty() || args.len() > 3 {
    return Err(InterpreterError::EvaluationError(
      "ImageCollage expects 1 to 3 arguments".into(),
    ));
  }

  // Parse fitting mode (2nd arg is always the fitting string)
  let fitting = if args.len() >= 2 {
    match &args[1] {
      Expr::String(s) => match s.as_str() {
        "Fill" | "Fit" | "Stretch" => s.clone(),
        _ => "Fit".to_string(),
      },
      _ => "Fit".to_string(),
    }
  } else {
    "Fit".to_string()
  };

  // Parse output size (3rd arg only)
  let explicit_size: Option<(u32, u32)> = if args.len() == 3 {
    match &args[2] {
      Expr::Integer(w) => Some((*w as u32, 0)), // width only, height computed later
      Expr::Real(w) => Some((*w as u32, 0)),
      Expr::List(dims) if dims.len() == 2 => {
        let w = crate::functions::math_ast::try_eval_to_f64(&dims[0])
          .unwrap_or(800.0) as u32;
        let h = crate::functions::math_ast::try_eval_to_f64(&dims[1])
          .unwrap_or(600.0) as u32;
        Some((w, h))
      }
      _ => None,
    }
  } else {
    None
  };

  // Parse image list from first argument
  struct ImageEntry {
    dyn_img: image::DynamicImage,
    orig_w: u32,
    orig_h: u32,
    weight: f64,
  }

  let mut entries: Vec<ImageEntry> = Vec::new();
  let mut max_channels: u8 = 1;

  // `{w1, w2, ...} -> {img1, img2, ...}` is the list of weighted images.
  if let Expr::Rule {
    pattern,
    replacement,
  } = &args[0]
    && let (Expr::List(weights), Expr::List(images)) =
      (pattern.as_ref(), replacement.as_ref())
    && weights.len() == images.len()
  {
    let mut rebuilt = args.to_vec();
    rebuilt[0] = Expr::List(
      weights
        .iter()
        .zip(images.iter())
        .map(|(w, img)| Expr::Rule {
          pattern: Box::new(w.clone()),
          replacement: Box::new(img.clone()),
        })
        .collect(),
    );
    return image_collage_ast(&rebuilt);
  }
  let Expr::List(list) = &args[0] else {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "ImageCollage::invarg: ",
      &args[0],
      " should be a list of images, a list of rules \
       weight -> image or a rule weights -> images.",
    ));
    return Ok(unevaluated("ImageCollage", args));
  };

  // Fast path: every item is a plain Image of the same width, height,
  // channel count, and image type, with no explicit size or fitting
  // override. Lay them out in a near-square grid (cols = ceil(sqrt(n)),
  // rows = ceil(n/cols)) and copy pixel data directly without
  // resampling.
  if args.len() == 1
    && let Some(out) = try_collage_same_shape(list)
  {
    return Ok(out);
  }

  for item in list {
    // Try direct image/weighted image
    if let Some((w, h, ch, data, _, weight)) = extract_image_weight(item) {
      if ch > max_channels {
        max_channels = ch;
      }
      entries.push(ImageEntry {
        dyn_img: expr_to_dynamic_image(w, h, ch, data),
        orig_w: w,
        orig_h: h,
        weight,
      });
      continue;
    }

    // Try paired format: {image, weight}
    if let Expr::List(pair) = item
      && pair.len() == 2
      && let Expr::Image {
        width,
        height,
        channels,
        data,
        ..
      } = &pair[0]
    {
      let weight =
        crate::functions::math_ast::try_eval_to_f64(&pair[1]).unwrap_or(1.0);
      if *channels > max_channels {
        max_channels = *channels;
      }
      entries.push(ImageEntry {
        dyn_img: expr_to_dynamic_image(*width, *height, *channels, data),
        orig_w: *width,
        orig_h: *height,
        weight,
      });
      continue;
    }

    crate::emit_message(&crate::syntax::format_message_with_expr(
      "ImageCollage::invimg: Expecting a list of images or graphics instead \
       of ",
      &args[0],
      ".",
    ));
    return Ok(unevaluated("ImageCollage", args));
  }

  if entries.is_empty() {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "ImageCollage::invarg: ",
      &args[0],
      " should be a list of images, a list of rules \
       weight -> image or a rule weights -> images.",
    ));
    return Ok(unevaluated("ImageCollage", args));
  }

  // Normalize weights
  let total_weight: f64 = entries.iter().map(|e| e.weight.abs()).sum();
  if total_weight < 1e-12 {
    return Err(InterpreterError::EvaluationError(
      "ImageCollage: total weight must be positive".into(),
    ));
  }
  let norm_weights: Vec<f64> = entries
    .iter()
    .map(|e| e.weight.abs() / total_weight)
    .collect();

  // Determine canvas size
  let total_area: f64 = entries
    .iter()
    .map(|e| (e.orig_w as f64) * (e.orig_h as f64))
    .sum();
  let (canvas_w, canvas_h) = match explicit_size {
    Some((w, 0)) => {
      // Width only: compute height from total area
      let h = (total_area / w as f64).max(1.0).round() as u32;
      (w, h)
    }
    Some((w, h)) => (w, h),
    None => {
      // Default: roughly preserve total area with 4:3 aspect
      let cw = (total_area * 4.0 / 3.0).sqrt().round() as u32;
      let ch = (total_area / cw as f64).round() as u32;
      (cw.max(1), ch.max(1))
    }
  };

  // Build layout items (index, weight)
  let items: Vec<(usize, f64)> = norm_weights
    .iter()
    .enumerate()
    .map(|(i, &w)| (i, w))
    .collect();

  let layout = layout_rows(&items, canvas_w as f64, canvas_h as f64);

  // Create canvas with background GrayLevel[0.2] = ~51
  let bg = image::Rgba([51u8, 51, 51, 255]);
  let mut canvas = image::RgbaImage::from_pixel(canvas_w, canvas_h, bg);

  // Place each image in its allocated rectangle
  for (idx, rect) in &layout {
    let entry = &entries[*idx];
    let cell_w = rect.w.round() as u32;
    let cell_h = rect.h.round() as u32;
    if cell_w == 0 || cell_h == 0 {
      continue;
    }

    let rgba_img = entry.dyn_img.to_rgba8();
    let placed = fit_image_to_cell(
      &rgba_img,
      entry.orig_w,
      entry.orig_h,
      cell_w,
      cell_h,
      &fitting,
      bg,
    );

    // Paste onto canvas
    image::imageops::overlay(
      &mut canvas,
      &placed,
      rect.x.round() as i64,
      rect.y.round() as i64,
    );
  }

  // Convert the RGBA canvas to the appropriate channel count
  let dyn_img = match max_channels {
    1 => image::DynamicImage::ImageLuma8(
      image::DynamicImage::ImageRgba8(canvas).to_luma8(),
    ),
    3 => image::DynamicImage::ImageRgb8(
      image::DynamicImage::ImageRgba8(canvas).to_rgb8(),
    ),
    _ => image::DynamicImage::ImageRgba8(canvas),
  };
  Ok(dynamic_image_to_expr(&dyn_img))
}

// ─── ImageAssemble ────────────────────────────────────────────────────────

/// Extract an image from an Expr, returning (DynamicImage, width, height).
/// Returns None for non-image exprs (e.g. Missing[]).
fn extract_image_for_assemble(
  expr: &Expr,
) -> Option<(image::DynamicImage, u32, u32)> {
  if let Expr::Image {
    width,
    height,
    channels,
    data,
    ..
  } = expr
  {
    Some((
      expr_to_dynamic_image(*width, *height, *channels, data),
      *width,
      *height,
    ))
  } else {
    None
  }
}

/// Resize or fit an image into a target cell according to fitting mode.
/// Returns an RGBA image of exactly (cell_w, cell_h).
fn fit_image_to_cell(
  img: &image::RgbaImage,
  orig_w: u32,
  orig_h: u32,
  cell_w: u32,
  cell_h: u32,
  fitting: &str,
  bg: image::Rgba<u8>,
) -> image::RgbaImage {
  match fitting {
    "Stretch" => image::imageops::resize(
      img,
      cell_w,
      cell_h,
      image::imageops::FilterType::Lanczos3,
    ),
    "Fit" => {
      let scale_w = cell_w as f64 / orig_w as f64;
      let scale_h = cell_h as f64 / orig_h as f64;
      let scale = scale_w.min(scale_h);
      let new_w = (orig_w as f64 * scale).round() as u32;
      let new_h = (orig_h as f64 * scale).round() as u32;
      let resized = image::imageops::resize(
        img,
        new_w.max(1),
        new_h.max(1),
        image::imageops::FilterType::Lanczos3,
      );
      let mut cell = image::RgbaImage::from_pixel(cell_w, cell_h, bg);
      let ox = cell_w.saturating_sub(new_w) / 2;
      let oy = cell_h.saturating_sub(new_h) / 2;
      image::imageops::overlay(&mut cell, &resized, ox as i64, oy as i64);
      cell
    }
    "Fill" => {
      let scale_w = cell_w as f64 / orig_w as f64;
      let scale_h = cell_h as f64 / orig_h as f64;
      let scale = scale_w.max(scale_h);
      let new_w = (orig_w as f64 * scale).round() as u32;
      let new_h = (orig_h as f64 * scale).round() as u32;
      let resized = image::imageops::resize(
        img,
        new_w.max(1),
        new_h.max(1),
        image::imageops::FilterType::Lanczos3,
      );
      let cx = new_w.saturating_sub(cell_w) / 2;
      let cy = new_h.saturating_sub(cell_h) / 2;
      image::imageops::crop_imm(
        &resized,
        cx,
        cy,
        cell_w.min(new_w),
        cell_h.min(new_h),
      )
      .to_image()
    }
    _ => {
      // None / default: place as-is, centered, with background fill
      let mut cell = image::RgbaImage::from_pixel(cell_w, cell_h, bg);
      let ox = cell_w.saturating_sub(orig_w) / 2;
      let oy = cell_h.saturating_sub(orig_h) / 2;
      image::imageops::overlay(&mut cell, img, ox as i64, oy as i64);
      cell
    }
  }
}

/// Fast path for `ImageAssemble[grid]` where every cell is an Image
/// with the same width, height, channels, and image type. Concatenates
/// the f64 buffers directly, preserving precision and image type.
fn try_assemble_same_shape(outer: &[Expr]) -> Option<Expr> {
  // Normalize to a 2D grid: if any item is a list, all must be lists.
  let is_2d = outer.iter().all(|e| matches!(e, Expr::List(_)));
  let rows: Vec<&[Expr]> = if is_2d {
    let mut out: Vec<&[Expr]> = Vec::with_capacity(outer.len());
    for r in outer {
      if let Expr::List(items) = r {
        out.push(items.as_ref());
      } else {
        return None;
      }
    }
    out
  } else {
    vec![outer]
  };
  if rows.is_empty() || rows[0].is_empty() {
    return None;
  }
  let cols = rows[0].len();
  if rows.iter().any(|r| r.len() != cols) {
    return None;
  }

  // Reference shape: take from the first cell.
  let (cw, ch_count, image_type, ch_first) = match &rows[0][0] {
    Expr::Image {
      width,
      height,
      channels,
      image_type,
      ..
    } => (*width, *height, *image_type, *channels),
    _ => return None,
  };

  // Every cell must match the reference shape and type.
  for row in &rows {
    for cell in *row {
      let Expr::Image {
        width,
        height,
        channels,
        image_type: t,
        ..
      } = cell
      else {
        return None;
      };
      if *width != cw
        || *height != ch_count
        || *channels != ch_first
        || *t != image_type
      {
        return None;
      }
    }
  }

  let num_rows = rows.len();
  let num_cols = cols;
  let cell_w = cw as usize;
  let cell_h = ch_count as usize;
  let c = ch_first as usize;
  let out_w = num_cols * cell_w;
  let out_h = num_rows * cell_h;
  let mut out = vec![0.0_f64; out_w * out_h * c];

  for (r, row) in rows.iter().enumerate() {
    for (col, cell) in row.iter().enumerate() {
      let Expr::Image { data, .. } = cell else {
        return None;
      };
      for y in 0..cell_h {
        for x in 0..cell_w {
          let src = (y * cell_w + x) * c;
          let dst = ((r * cell_h + y) * out_w + col * cell_w + x) * c;
          for k in 0..c {
            out[dst + k] = data[src + k];
          }
        }
      }
    }
  }

  Some(Expr::Image {
    color_space: None,
    display_size: None,
    width: out_w as u32,
    height: out_h as u32,
    channels: ch_first,
    data: Arc::new(out),
    image_type,
  })
}

/// ImageAssemble[{{im11,...,im1n},...,{imm1,...,immn}}] — assemble grid.
/// ImageAssemble[{im1,...,imn}] — assemble as single row.
/// ImageAssemble[grid, fitting] — with fitting mode.
pub fn image_assemble_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.is_empty() || args.len() > 2 {
    return Err(InterpreterError::EvaluationError(
      "ImageAssemble expects 1 or 2 arguments".into(),
    ));
  }

  // Parse fitting mode
  let fitting = if args.len() == 2 {
    match &args[1] {
      Expr::String(s) => s.clone(),
      Expr::Identifier(s) if s == "None" => "None".to_string(),
      _ => "None".to_string(),
    }
  } else {
    "None".to_string()
  };

  let bg = image::Rgba([0u8, 0, 0, 255]); // Black background (Automatic)

  // Parse the grid from the first argument
  let Expr::List(outer) = &args[0] else {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "ImageAssemble::imginv: Expecting an image or graphics or an array of \
       images or graphics instead of ",
      &args[0],
      ".",
    ));
    return Ok(unevaluated("ImageAssemble", args));
  };

  if outer.is_empty() {
    crate::emit_message(
      "ImageAssemble::imginv: Expecting an image or graphics or an array of \
       images or graphics instead of {}.",
    );
    return Ok(unevaluated("ImageAssemble", args));
  }

  // Fast path: every cell is an Image of the same width, height,
  // channel count, and image type. Concatenate the f64 buffers
  // directly without going through the image crate's u8 buffer.
  if fitting == "None"
    && let Some(out) = try_assemble_same_shape(outer)
  {
    return Ok(out);
  }

  // Determine max channels across all input images
  let mut max_channels: u8 = 1;
  fn count_channels_in_list(items: &[Expr], max_ch: &mut u8) {
    for item in items {
      if let Expr::Image { channels, .. } = item {
        if *channels > *max_ch {
          *max_ch = *channels;
        }
      } else if let Expr::List(sub) = item {
        count_channels_in_list(sub, max_ch);
      }
    }
  }
  count_channels_in_list(outer, &mut max_channels);

  // Determine if it's a 2D grid or a flat list (single row)
  let is_2d = outer.iter().all(|e| matches!(e, Expr::List(_)));

  // Build grid: Vec<Vec<Option<(DynamicImage, w, h)>>>
  let grid: Vec<Vec<Option<(image::DynamicImage, u32, u32)>>> = if is_2d {
    outer
      .iter()
      .map(|row_expr| {
        if let Expr::List(row_items) = row_expr {
          row_items.iter().map(extract_image_for_assemble).collect()
        } else {
          vec![extract_image_for_assemble(row_expr)]
        }
      })
      .collect()
  } else {
    // Flat list → single row
    vec![outer.iter().map(extract_image_for_assemble).collect()]
  };

  let num_rows = grid.len();
  let num_cols = grid.iter().map(std::vec::Vec::len).max().unwrap_or(0);
  // An array without a single image is no array of images.
  if grid.iter().flatten().all(Option::is_none) {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "ImageAssemble::imginv: Expecting an image or graphics or an array of \
       images or graphics instead of ",
      &args[0],
      ".",
    ));
    return Ok(unevaluated("ImageAssemble", args));
  }

  // Compute column widths and row heights
  // Each column gets the max width of images in that column
  // Each row gets the max height of images in that row
  let mut col_widths = vec![0u32; num_cols];
  let mut row_heights = vec![0u32; num_rows];

  for (r, row) in grid.iter().enumerate() {
    for (c, cell) in row.iter().enumerate() {
      if let Some((_, w, h)) = cell {
        if *w > col_widths[c] {
          col_widths[c] = *w;
        }
        if *h > row_heights[r] {
          row_heights[r] = *h;
        }
      }
    }
  }

  // When no fitting is specified, verify commensurate sizes:
  // all images in a row must have the same height,
  // all images in a column must have the same width.
  if fitting == "None" && args.len() < 2 {
    for (r, row) in grid.iter().enumerate() {
      let expected_h = row_heights[r];
      for cell in row {
        if let Some((_, _, h)) = cell
          && *h != expected_h
        {
          crate::emit_message(
            "ImageAssemble::row: \
               Expecting images of the same height in one row.",
          );
          return Ok(unevaluated("ImageAssemble", args));
        }
      }
    }
    for c in 0..num_cols {
      let expected_w = col_widths[c];
      for row in &grid {
        if let Some(Some((_, w, _))) = row.get(c)
          && *w != expected_w
        {
          crate::emit_message(
            "ImageAssemble::col: \
               Expecting images of the same width in one column.",
          );
          return Ok(unevaluated("ImageAssemble", args));
        }
      }
    }
  }

  // Total canvas size
  let canvas_w: u32 = col_widths.iter().sum();
  let canvas_h: u32 = row_heights.iter().sum();
  if canvas_w == 0 || canvas_h == 0 {
    return Err(InterpreterError::EvaluationError(
      "ImageAssemble: resulting image has zero dimensions".into(),
    ));
  }

  // Create canvas
  let mut canvas = image::RgbaImage::from_pixel(canvas_w, canvas_h, bg);

  // Place each image
  let mut y_offset = 0u32;
  for (r, row) in grid.iter().enumerate() {
    let mut x_offset = 0u32;
    for (c, cell) in row.iter().enumerate() {
      let cell_w = col_widths[c];
      let cell_h = row_heights[r];

      if cell_w > 0
        && cell_h > 0
        && let Some((dyn_img, orig_w, orig_h)) = cell
      {
        let rgba = dyn_img.to_rgba8();
        let placed = if *orig_w == cell_w && *orig_h == cell_h {
          rgba
        } else {
          fit_image_to_cell(
            &rgba, *orig_w, *orig_h, cell_w, cell_h, &fitting, bg,
          )
        };
        image::imageops::overlay(
          &mut canvas,
          &placed,
          x_offset as i64,
          y_offset as i64,
        );
      }
      // Missing cells stay as background

      x_offset += cell_w;
    }
    y_offset += row_heights[r];
  }

  // Convert the RGBA canvas to the appropriate channel count
  let dyn_img = match max_channels {
    1 => image::DynamicImage::ImageLuma8(
      image::DynamicImage::ImageRgba8(canvas).to_luma8(),
    ),
    3 => image::DynamicImage::ImageRgb8(
      image::DynamicImage::ImageRgba8(canvas).to_rgb8(),
    ),
    _ => image::DynamicImage::ImageRgba8(canvas),
  };
  Ok(dynamic_image_to_expr(&dyn_img))
}

// ─── I/O functions (Phase 4) ──────────────────────────────────────────────

/// Decode raw image bytes (PNG, JPEG, etc.) into an Expr::Image.
pub fn import_image_from_bytes(bytes: &[u8]) -> Result<Expr, InterpreterError> {
  let img = image::load_from_memory(bytes).map_err(|e| {
    InterpreterError::EvaluationError(format!(
      "Import: cannot decode image: {e}"
    ))
  })?;
  Ok(dynamic_image_to_expr(&img))
}

/// Import an image file and return an Expr::Image
#[cfg(not(target_arch = "wasm32"))]
pub fn import_image(path: &str) -> Result<Expr, InterpreterError> {
  // Match wolframscript: emit Import::nffil before returning $Failed for a
  // missing file. Other failures (e.g. corrupt image) still return $Failed
  // but without the not-found message.
  if !crate::vfs::exists(path) {
    crate::emit_message(&format!(
      "Import::nffil: File {path} not found during Import."
    ));
    return Ok(fail_expr());
  }
  let Ok(img) = image::open(crate::vfs::resolve(path)) else {
    // Wolfram returns $Failed when the file cannot be opened
    return Ok(fail_expr());
  };
  Ok(dynamic_image_to_expr(&img))
}

// ─── Rasterize ──────────────────────────────────────────────────────────────

/// Serif faces to draw generic "serif" text in, most Times-like first:
/// Times itself, then the faces metric-compatible with it, then common
/// general-purpose serif faces.
#[cfg(not(target_arch = "wasm32"))]
const SERIF_FAMILY_PREFERENCE: &[&str] = &[
  "Times New Roman",
  "Times",
  "Liberation Serif",
  "Tinos",
  "TeX Gyre Termes",
  "Nimbus Roman",
  "Nimbus Roman No9 L",
  "STIX Two Text",
  "Noto Serif",
  "DejaVu Serif",
  "FreeSerif",
  "Georgia",
];

/// The most Times-like serif family among the installed font `families`
/// (compared case-insensitively), or `None` when none of the known serif
/// faces is installed.
#[cfg(not(target_arch = "wasm32"))]
pub fn preferred_serif_family<'a>(
  families: impl IntoIterator<Item = &'a str>,
) -> Option<&'static str> {
  let installed: std::collections::HashSet<String> =
    families.into_iter().map(str::to_ascii_lowercase).collect();
  SERIF_FAMILY_PREFERENCE
    .iter()
    .copied()
    .find(|candidate| installed.contains(&candidate.to_ascii_lowercase()))
}

/// Populate a usvg font database with the embedded fallback fonts and wire
/// each CSS generic family to a reasonable default. This is shared by the
/// raster (`rasterize_svg`) and PDF (`svg_to_pdf_bytes`) export paths and by
/// Woxi Studio's renderers, so that SVGs referring to
/// `font-family="sans-serif"` (emitted by Plot and friends) still render
/// when no matching system font is installed.
///
/// We ship:
/// - **Atkinson Hyperlegible Next** (OFL, variable-weight) as the
///   sans-serif / serif fallback; its Latin + Latin-Extended coverage is
///   more than enough for tick labels, axis labels, titles, and similar
///   plot chrome, and it was literally designed for on-screen legibility.
/// - **Atkinson Hyperlegible Mono** (OFL) as the monospace fallback; it
///   shares the same hyperlegible design language as its proportional
///   sibling. This is a static Regular instance of the variable font:
///   usvg ignores font variations and draws a variable font's default
///   instance, which for the Mono font is ExtraLight — too thin to read
///   at typeset-output sizes.
/// - Static **Bold** instances of both (`fonttools varLib.instancer
///   wght=700`) for the same reason: usvg would otherwise draw
///   `font-weight="bold"` text with the regular outlines.
/// - Static **Italic** and **Bold Italic** instances of Atkinson
///   Hyperlegible Next: usvg never slants glyphs itself, so without a
///   dedicated italic face `font-style="italic"` text (`Style[…, Italic]`,
///   `FontSlant -> Italic`, TraditionalForm variables) would draw upright.
///
/// All bundled Atkinson files carry an `OS/2.ySubscriptYOffset` of 400
/// (upstream: 75). usvg lowers `baseline-shift="sub"` by exactly that
/// metric, and 0.075 em left subscripts sitting on the baseline. Typeset
/// text is drawn with `dominant-baseline="central"`, which usvg resolves
/// per span, raising a 70% subscript's baseline by 0.105 em of the base
/// font; 0.4 em of the subscript (0.28 em of the base) minus that gives
/// the 0.17 em drop Wolfram's typesetter uses.
///
/// Anything with exotic glyphs outside the embedded fonts will fall
/// through to `load_system_fonts()`.
#[cfg(not(target_arch = "wasm32"))]
pub fn load_embedded_fonts(fontdb: &mut resvg::usvg::fontdb::Database) {
  fontdb.load_font_data(woxi_data::ATKINSON_MONO_REGULAR_TTF.to_vec());
  fontdb.load_font_data(woxi_data::ATKINSON_MONO_BOLD_TTF.to_vec());
  fontdb.load_font_data(woxi_data::ATKINSON_NEXT_BOLD_TTF.to_vec());
  fontdb.load_font_data(woxi_data::ATKINSON_NEXT_VARIABLE_TTF.to_vec());
  fontdb.load_font_data(woxi_data::ATKINSON_NEXT_ITALIC_TTF.to_vec());
  fontdb.load_font_data(woxi_data::ATKINSON_NEXT_BOLD_ITALIC_TTF.to_vec());
  fontdb.set_monospace_family("Atkinson Hyperlegible Mono");
  fontdb.set_sans_serif_family("Atkinson Hyperlegible Next");
  // Text set in `FontFamily -> "Times"` is measured with Times-like
  // advances, so a "serif" request has to be drawn in an installed
  // Times-like face: the wider sans-serif would overrun the room the
  // layout gave it. We don't ship a serif face, so only without any
  // installed one fall back to the sans-serif rather than leaving
  // "serif" unresolved.
  let serif = preferred_serif_family(
    fontdb
      .faces()
      .flat_map(|face| face.families.iter().map(|(name, _)| name.as_str())),
  )
  .unwrap_or("Atkinson Hyperlegible Next");
  fontdb.set_serif_family(serif);
  fontdb.set_cursive_family("Atkinson Hyperlegible Next");
  fontdb.set_fantasy_family("Atkinson Hyperlegible Next");
}

/// Prepare the text of `svg` for usvg (rasterization or PDF export), so
/// usvg lays it out the way a browser does: pin its script shifts
/// ([`pin_script_baseline_shifts`]), keep combining marks in the run of
/// their base ([`unwrap_spans_before_combining_marks`]) and slant italic
/// text whose face has no italic ([`synthesize_oblique_text`]).
/// Call this on every SVG before it is parsed with usvg.
#[cfg(not(target_arch = "wasm32"))]
pub fn prepare_svg_text<'a>(
  svg: &'a str,
  fontdb: &resvg::usvg::fontdb::Database,
) -> std::borrow::Cow<'a, str> {
  use std::borrow::Cow;
  let pinned = pin_script_baseline_shifts(svg);
  let unwrapped = match unwrap_spans_before_combining_marks(&pinned) {
    Cow::Borrowed(_) => None,
    Cow::Owned(s) => Some(s),
  };
  let text = unwrapped.as_deref().unwrap_or(&pinned);
  match synthesize_oblique_text(text, fontdb) {
    Cow::Owned(s) => Cow::Owned(s),
    Cow::Borrowed(_) => match (unwrapped, pinned) {
      (Some(s), _) => Cow::Owned(s),
      (None, Cow::Owned(s)) => Cow::Owned(s),
      (None, Cow::Borrowed(_)) => Cow::Borrowed(svg),
    },
  }
}

/// How far a subscript (`baseline-shift="sub"`) is lowered, in ems of the
/// script itself: the `OS/2` subscript offset of the bundled Atkinson
/// Hyperlegible faces, which the text layout assumes.
pub const SUBSCRIPT_SHIFT_EM: f64 = 0.4;

/// How far a superscript (`baseline-shift="super"`) is raised, in ems of
/// the script itself (the bundled faces' `OS/2` superscript offset).
pub const SUPERSCRIPT_SHIFT_EM: f64 = 0.35;

/// Replace the keyword shifts `baseline-shift="sub"` and `"super"` of `svg`
/// with the explicit shifts of the bundled faces ([`SUBSCRIPT_SHIFT_EM`],
/// [`SUPERSCRIPT_SHIFT_EM`]).
///
/// usvg takes a keyword shift from the `OS/2` table of the face the span
/// is drawn in, and in a centrally aligned line (`dominant-baseline=
/// "central"`) also lifts a smaller span by the difference of its central
/// baseline. Serif faces such as Liberation Serif (what `FontFamily ->
/// "Times"` resolves to) have so small a subscript offset that the lift
/// cancels it, and a `Subscript` in a Times `Grid` cell sat on the
/// baseline. With explicit shifts every face places its scripts the way
/// the layout measured them; the bundled faces render unchanged.
pub fn pin_script_baseline_shifts(svg: &str) -> std::borrow::Cow<'_, str> {
  use std::borrow::Cow;
  const SUB: &str = "baseline-shift=\"sub\"";
  const SUPER: &str = "baseline-shift=\"super\"";
  if !svg.contains(SUB) && !svg.contains(SUPER) {
    return Cow::Borrowed(svg);
  }
  Cow::Owned(
    svg
      .replace(SUB, &format!("baseline-shift=\"-{SUBSCRIPT_SHIFT_EM}em\""))
      .replace(
        SUPER,
        &format!("baseline-shift=\"{SUPERSCRIPT_SHIFT_EM}em\""),
      ),
  )
}

/// Slant of synthesized oblique text: the 14° CSS uses for
/// `font-style: oblique` when a font family has no slanted face.
#[cfg(not(target_arch = "wasm32"))]
const SYNTHETIC_OBLIQUE_DEGREES: f64 = 14.0;

/// Keep every combining mark of a `<text>` element in the first styled run
/// of its text chunk.
///
/// usvg shapes a text chunk (the characters between two absolute `x`/`y`
/// positions) as a whole, then overwrites the glyphs of each later run
/// (each `<tspan>` boundary starts one) with that run's shaping. A base
/// character and its combining marks form one cluster of several glyphs
/// that all carry the base's byte index, and the overwrite matches the mark
/// glyph to the base glyph and deletes the glyphs after it. So a vector
/// arrow `p⃗` or hat `x̂` set in a later run (`∠(<tspan>p⃗</tspan>, …)`)
/// drops the following characters or panics the layout outright.
///
/// The elements opened from the start of such a chunk up to its last
/// combining mark are unwrapped (their tags removed, their text kept), so
/// the marks fall in the chunk's first run. That run then takes the
/// enclosing element's style; elements after the last mark keep theirs.
#[cfg(not(target_arch = "wasm32"))]
pub fn unwrap_spans_before_combining_marks(
  svg: &str,
) -> std::borrow::Cow<'_, str> {
  use std::borrow::Cow;
  use unicode_normalization::char::is_combining_mark;

  enum Token {
    /// Start tag: byte range, whether it sets an absolute `x`/`y`.
    Open(std::ops::Range<usize>, bool),
    /// End tag: byte range.
    Close(std::ops::Range<usize>),
    /// Character data: whether it holds a combining mark.
    Text(bool),
  }

  fn decode_has_mark(text: &str) -> bool {
    if text.chars().any(is_combining_mark) {
      return true;
    }
    // Numeric character references (`&#x20D7;`, `&#8407;`).
    text.split("&#").skip(1).any(|rest| {
      let Some(end) = rest.find(';') else {
        return false;
      };
      let code = &rest[..end];
      let value = match code.strip_prefix(['x', 'X']) {
        Some(hex) => u32::from_str_radix(hex, 16).ok(),
        None => code.parse().ok(),
      };
      value
        .and_then(char::from_u32)
        .is_some_and(is_combining_mark)
    })
  }

  fn sets_position(tag: &str) -> bool {
    tag
      .split(|c: char| c.is_whitespace())
      .skip(1)
      .any(|attr| attr.starts_with("x=") || attr.starts_with("y="))
  }

  if !svg.chars().any(is_combining_mark) && !svg.contains("&#") {
    return Cow::Borrowed(svg);
  }

  // Byte ranges of the tags to remove.
  let mut removals: Vec<std::ops::Range<usize>> = Vec::new();
  let mut search = 0;
  while let Some(found) = svg[search..].find("<text") {
    let start = search + found;
    let after_name = start + "<text".len();
    search = after_name;
    // `<textPath>` and friends are not `<text>` elements.
    if !svg[after_name..].starts_with(|c: char| c.is_whitespace() || c == '>') {
      continue;
    }
    let Some(open_end) = svg[start..].find('>').map(|i| start + i + 1) else {
      break;
    };
    if svg[..open_end].ends_with("/>") {
      continue;
    }
    let Some(close) = svg[open_end..].find("</text>").map(|i| open_end + i)
    else {
      break;
    };
    search = close;
    let inner = &svg[open_end..close];
    if inner.contains("<textPath") || inner.contains("<!") {
      continue;
    }

    // Tokenize the element's content.
    let mut tokens = Vec::new();
    let mut pos = 0;
    while pos < inner.len() {
      if inner[pos..].starts_with('<') {
        let Some(end) = inner[pos..].find('>').map(|i| pos + i + 1) else {
          break;
        };
        let tag = &inner[pos..end];
        let range = open_end + pos..open_end + end;
        if tag.starts_with("</") {
          tokens.push(Token::Close(range));
        } else if !tag.ends_with("/>") && !tag.starts_with("<?") {
          tokens.push(Token::Open(range, sets_position(tag)));
        }
        pos = end;
      } else {
        let end = inner[pos..].find('<').map_or(inner.len(), |i| pos + i);
        tokens.push(Token::Text(decode_has_mark(&inner[pos..end])));
        pos = end;
      }
    }

    // Pair each start tag with its end tag.
    let mut partner = vec![None; tokens.len()];
    let mut stack = Vec::new();
    for (i, token) in tokens.iter().enumerate() {
      match token {
        Token::Open(..) => stack.push(i),
        Token::Close(_) => {
          if let Some(open) = stack.pop() {
            partner[open] = Some(i);
            partner[i] = Some(open);
          }
        }
        Token::Text(_) => {}
      }
    }

    // Walk the chunks: find, per chunk, the last combining mark that lies
    // past the chunk's first run, and unwrap the elements opened before it.
    let mut unwrap = vec![false; tokens.len()];
    let mut chunk_start = 0;
    let mut text_seen = false;
    let mut boundary_after_text = false;
    let mut last_bad: Option<usize> = None;
    let flush =
      |chunk_start: usize, last_bad: Option<usize>, unwrap: &mut [bool]| {
        let Some(last) = last_bad else { return };
        for i in chunk_start..last {
          if matches!(tokens[i], Token::Open(..))
            && let Some(close) = partner[i]
          {
            unwrap[i] = true;
            unwrap[close] = true;
          }
        }
      };
    for (i, token) in tokens.iter().enumerate() {
      match token {
        Token::Open(_, true) => {
          flush(chunk_start, last_bad.take(), &mut unwrap);
          // The positioned element itself starts the new chunk and stays.
          chunk_start = i + 1;
          text_seen = false;
          boundary_after_text = false;
        }
        Token::Open(..) | Token::Close(_) => {
          boundary_after_text |= text_seen;
        }
        Token::Text(has_mark) => {
          if *has_mark && boundary_after_text {
            last_bad = Some(i);
          }
          text_seen = true;
        }
      }
    }
    flush(chunk_start, last_bad, &mut unwrap);

    for (i, token) in tokens.iter().enumerate() {
      if unwrap[i] {
        match token {
          Token::Open(range, _) | Token::Close(range) => {
            removals.push(range.clone());
          }
          Token::Text(_) => {}
        }
      }
    }
  }

  if removals.is_empty() {
    return Cow::Borrowed(svg);
  }
  removals.sort_by_key(|r| r.start);
  let mut out = String::with_capacity(svg.len());
  let mut pos = 0;
  for range in removals {
    out.push_str(&svg[pos..range.start]);
    pos = range.end;
  }
  out.push_str(&svg[pos..]);
  Cow::Owned(out)
}

/// Slant the `<text>` elements of `svg` that are set entirely in italics
/// but whose font family has no italic (or oblique) face in `fontdb`.
///
/// Browsers synthesize an oblique face for `font-style="italic"` when a
/// family has none, but usvg draws the upright outlines instead, so
/// `Style[..., Italic]` text (plot labels, axes labels, `Text` primitives)
/// would rasterize upright. The embedded Atkinson Hyperlegible Next ships
/// real italic faces; this covers the families that don't, such as the
/// embedded Atkinson Hyperlegible Mono or an installed font.
/// Each such element gets a `skewX` about its anchor point, which leaves
/// the anchor where it was and leans the glyphs like an oblique face.
///
/// Text that mixes italic and upright runs is left as is: SVG cannot
/// transform a `<tspan>` on its own. [`prepare_svg_text`] applies
/// this to every SVG before it is parsed for rasterization or PDF export.
#[cfg(not(target_arch = "wasm32"))]
pub fn synthesize_oblique_text<'a>(
  svg: &'a str,
  fontdb: &resvg::usvg::fontdb::Database,
) -> std::borrow::Cow<'a, str> {
  use resvg::usvg::roxmltree;
  use std::borrow::Cow;

  if !svg.contains("italic") && !svg.contains("oblique") {
    return Cow::Borrowed(svg);
  }
  let options = roxmltree::ParsingOptions {
    allow_dtd: true,
    ..Default::default()
  };
  let Ok(doc) = roxmltree::Document::parse_with_options(svg, options) else {
    return Cow::Borrowed(svg);
  };

  // (byte offset, text to insert or replace with, length replaced)
  let mut edits: Vec<(usize, String, usize)> = Vec::new();
  for text in doc
    .descendants()
    .filter(|n| n.is_element() && n.tag_name().name() == "text")
  {
    if !text_is_all_italic(text)
      || has_slanted_face(text, fontdb)
      || text
        .ancestors()
        .skip(1)
        .any(|a| a.tag_name().name() == "text")
    {
      continue;
    }
    let (x, y) = text_anchor(text);
    let skew = format!(
      "translate({x} {y}) skewX({}) translate({} {})",
      -SYNTHETIC_OBLIQUE_DEGREES, -x, -y
    );
    if let Some(attr) = text.attribute_node("transform") {
      let range = attr.range_value();
      let existing = &svg[range.clone()];
      edits.push((range.start, format!("{existing} {skew}"), range.len()));
    } else {
      // Insert the attribute right after the element name.
      let start = text.range().start + 1;
      let name_len = svg[start..]
        .find(|c: char| c.is_whitespace() || c == '>' || c == '/')
        .unwrap_or(0);
      edits.push((start + name_len, format!(" transform=\"{skew}\""), 0));
    }
  }
  if edits.is_empty() {
    return Cow::Borrowed(svg);
  }

  let mut out = String::with_capacity(svg.len() + edits.len() * 64);
  let mut pos = 0;
  for (at, insert, replaced) in edits {
    out.push_str(&svg[pos..at]);
    out.push_str(&insert);
    pos = at + replaced;
  }
  out.push_str(&svg[pos..]);
  Cow::Owned(out)
}

/// Widen every stroke of `svg` that would be drawn thinner than one device
/// pixel to exactly one device pixel, the way the Wolfram front end draws
/// hairlines.
///
/// Wolfram exports the default grid lines, mesh lines and framed-plot
/// axes as 0.2 pt strokes, and Woxi writes them the same width, but on
/// screen the front end never draws a line thinner than a pixel. Rasterized
/// as is, such a stroke covers a fifth of a pixel, and a translucent one
/// (`GridLines` are `GrayLevel[0.5, 0.4]`) all but vanishes.
///
/// `scale_factor` is the number of device pixels per CSS pixel the SVG is
/// rasterized at. The scale of the `<svg>` viewports (`viewBox` onto
/// `width`×`height`) and of `transform` attributes is tracked down the tree. A zero `stroke-width` (no stroke) and strokes in
/// definitions (`<clipPath>`, `<marker>`, `<pattern>`, …) are left alone.
#[cfg(not(target_arch = "wasm32"))]
pub fn widen_hairline_strokes(
  svg: &str,
  scale_factor: f64,
) -> std::borrow::Cow<'_, str> {
  use resvg::usvg::roxmltree;
  use std::borrow::Cow;

  if !svg.contains("stroke") || scale_factor.is_nan() || scale_factor <= 0.0 {
    return Cow::Borrowed(svg);
  }
  let options = roxmltree::ParsingOptions {
    allow_dtd: true,
    ..Default::default()
  };
  let Ok(doc) = roxmltree::Document::parse_with_options(svg, options) else {
    return Cow::Borrowed(svg);
  };

  const SHAPES: [&str; 7] = [
    "path", "line", "polyline", "polygon", "rect", "circle", "ellipse",
  ];
  const DEFINITIONS: [&str; 7] = [
    "defs",
    "clipPath",
    "mask",
    "marker",
    "pattern",
    "symbol",
    "linearGradient",
  ];

  // (byte offset, text to insert or replace with, length replaced)
  let mut edits: Vec<(usize, String, usize)> = Vec::new();
  for node in doc
    .descendants()
    .filter(|n| n.is_element() && SHAPES.contains(&n.tag_name().name()))
  {
    if node
      .ancestors()
      .any(|a| DEFINITIONS.contains(&a.tag_name().name()))
    {
      continue;
    }
    let stroked = node
      .ancestors()
      .find_map(|a| own_svg_property(a, "stroke"))
      .is_some_and(|s| s != "none" && s != "transparent");
    if !stroked {
      continue;
    }
    let width = match node
      .ancestors()
      .find_map(|a| own_svg_property(a, "stroke-width"))
    {
      None => 1.0,
      Some(w) => match parse_svg_user_length(w) {
        Some(w) => w,
        None => continue,
      },
    };
    if width <= 0.0 {
      continue;
    }
    let scale = scale_factor * svg_user_scale(node);
    if !(scale > 0.0 && scale.is_finite()) || width * scale >= 1.0 {
      continue;
    }
    let widened = format!("{}", (1.0 / scale * 1e4).round() / 1e4);
    let own_style_width = node.attribute_node("style").and_then(|style| {
      let value = style.value();
      let mut offset = 0;
      for decl in value.split(';') {
        if let Some((key, val)) = decl.split_once(':')
          && key.trim() == "stroke-width"
        {
          let lead = val.len() - val.trim_start().len();
          let start = style.range_value().start + offset + key.len() + 1 + lead;
          return Some((start, val.trim().len()));
        }
        offset += decl.len() + 1;
      }
      None
    });
    if let Some((start, len)) = own_style_width {
      edits.push((start, widened, len));
    } else if let Some(attr) = node.attribute_node("stroke-width") {
      let range = attr.range_value();
      edits.push((range.start, widened, range.len()));
    } else {
      // Insert the attribute right after the element name.
      let start = node.range().start + 1;
      let name_len = svg[start..]
        .find(|c: char| c.is_whitespace() || c == '>' || c == '/')
        .unwrap_or(0);
      edits.push((start + name_len, format!(" stroke-width=\"{widened}\""), 0));
    }
  }
  if edits.is_empty() {
    return Cow::Borrowed(svg);
  }
  edits.sort_by_key(|e| e.0);

  let mut out = String::with_capacity(svg.len() + edits.len() * 24);
  let mut pos = 0;
  for (at, insert, replaced) in edits {
    out.push_str(&svg[pos..at]);
    out.push_str(&insert);
    pos = at + replaced;
  }
  out.push_str(&svg[pos..]);
  Cow::Owned(out)
}

/// A length in SVG user units (`"2"`, `"2px"`); `None` for relative units
/// (`%`, `em`) whose size is not known here.
#[cfg(not(target_arch = "wasm32"))]
fn parse_svg_user_length(s: &str) -> Option<f64> {
  let s = s.trim();
  let s = s.strip_suffix("px").unwrap_or(s).trim_end();
  s.parse::<f64>().ok().filter(|v| v.is_finite())
}

/// How many CSS pixels one user unit of `node` spans: the product of the
/// `transform` scales and `<svg>` viewBox scales from `node` up to the
/// root.
#[cfg(not(target_arch = "wasm32"))]
fn svg_user_scale(node: resvg::usvg::roxmltree::Node<'_, '_>) -> f64 {
  let mut scale = 1.0;
  for a in node
    .ancestors()
    .filter(resvg::usvg::roxmltree::Node::is_element)
  {
    if let Some(t) = a.attribute("transform") {
      scale *= svg_transform_scale(t);
    }
    if a.tag_name().name() == "svg" {
      scale *= svg_viewbox_scale(a);
    }
  }
  scale
}

/// The scale `transform` applies to lengths: the square root of the
/// determinant of its linear part (rotations and skews keep areas).
#[cfg(not(target_arch = "wasm32"))]
fn svg_transform_scale(transform: &str) -> f64 {
  let mut det = 1.0;
  for part in transform.split(')') {
    let Some((name, args)) = part.split_once('(') else {
      continue;
    };
    let nums: Vec<f64> = args
      .split(|c: char| c == ',' || c.is_whitespace())
      .filter(|s| !s.is_empty())
      .filter_map(|s| s.parse().ok())
      .collect();
    det *= match (name.trim(), nums.as_slice()) {
      ("scale", [s]) => s * s,
      ("scale", [sx, sy]) => sx * sy,
      ("matrix", [a, b, c, d, _, _]) => a * d - b * c,
      _ => 1.0,
    };
  }
  det.abs().sqrt()
}

/// The scale an `<svg>` maps its `viewBox` onto its viewport with
/// (`preserveAspectRatio` meet: the smaller of the two axis scales);
/// 1 without a `viewBox` or a size.
#[cfg(not(target_arch = "wasm32"))]
fn svg_viewbox_scale(node: resvg::usvg::roxmltree::Node<'_, '_>) -> f64 {
  let Some(vb) = node.attribute("viewBox") else {
    return 1.0;
  };
  let vb: Vec<f64> = vb
    .split(|c: char| c == ',' || c.is_whitespace())
    .filter(|s| !s.is_empty())
    .filter_map(|s| s.parse().ok())
    .collect();
  let [_, _, vw, vh] = vb.as_slice() else {
    return 1.0;
  };
  let size = |name: &str, extent: f64| {
    node
      .attribute(name)
      .and_then(parse_svg_user_length)
      .filter(|_| extent > 0.0)
      .map(|v| v / extent)
  };
  match (size("width", *vw), size("height", *vh)) {
    (Some(sx), Some(sy)) => sx.min(sy),
    (Some(s), None) | (None, Some(s)) => s,
    (None, None) => 1.0,
  }
}

/// The value of the presentation property `name` on `node` itself, from
/// its `style` attribute (which takes precedence) or the plain attribute.
#[cfg(not(target_arch = "wasm32"))]
fn own_svg_property<'a>(
  node: resvg::usvg::roxmltree::Node<'a, '_>,
  name: &str,
) -> Option<&'a str> {
  let from_style = node.attribute("style").and_then(|style| {
    style.split(';').find_map(|decl| {
      let (key, value) = decl.split_once(':')?;
      (key.trim() == name).then(|| value.trim())
    })
  });
  from_style.or_else(|| node.attribute(name).map(str::trim))
}

/// The inherited value of the presentation property `name` at `node`.
#[cfg(not(target_arch = "wasm32"))]
fn inherited_svg_property<'a>(
  node: resvg::usvg::roxmltree::Node<'a, '_>,
  name: &str,
) -> Option<&'a str> {
  node
    .ancestors()
    .filter(resvg::usvg::roxmltree::Node::is_element)
    .find_map(|n| own_svg_property(n, name).filter(|v| *v != "inherit"))
}

/// Whether every visible character of the `<text>` element is drawn in an
/// italic or oblique style.
#[cfg(not(target_arch = "wasm32"))]
fn text_is_all_italic(text: resvg::usvg::roxmltree::Node) -> bool {
  let mut runs = text
    .descendants()
    .filter(|n| n.is_text() && n.text().is_some_and(|t| !t.trim().is_empty()))
    .peekable();
  runs.peek().is_some()
    && runs.all(|run| {
      run.parent().is_some_and(|parent| {
        let style = inherited_svg_property(parent, "font-style");
        style.is_some_and(|s| s == "italic" || s.starts_with("oblique"))
      })
    })
}

/// Whether the font usvg would pick for the `<text>` element has an italic
/// or oblique face of its own, so no slant needs to be synthesized.
#[cfg(not(target_arch = "wasm32"))]
fn has_slanted_face(
  text: resvg::usvg::roxmltree::Node,
  fontdb: &resvg::usvg::fontdb::Database,
) -> bool {
  use resvg::usvg::fontdb::{Family, Query, Style, Weight};

  // Look at the font of the first visible run, as that decides the face.
  let run_parent = text
    .descendants()
    .find(|n| n.is_text() && n.text().is_some_and(|t| !t.trim().is_empty()))
    .and_then(|n| n.parent())
    .unwrap_or(text);
  // The default family `svg_render_options` gives usvg when none is set.
  let family_list = inherited_svg_property(run_parent, "font-family")
    .unwrap_or(DEFAULT_SVG_FONT_FAMILY);
  let families: Vec<Family> = family_list
    .split(',')
    .map(|f| f.trim().trim_matches(|c| c == '"' || c == '\''))
    .filter(|f| !f.is_empty())
    .map(|f| match f {
      "serif" => Family::Serif,
      "sans-serif" => Family::SansSerif,
      "monospace" => Family::Monospace,
      "cursive" => Family::Cursive,
      "fantasy" => Family::Fantasy,
      name => Family::Name(name),
    })
    .collect();
  let weight = match inherited_svg_property(run_parent, "font-weight") {
    Some("bold" | "bolder") => Weight::BOLD,
    Some("lighter") => Weight::LIGHT,
    Some(w) => w.parse().map_or(Weight::NORMAL, Weight),
    None => Weight::NORMAL,
  };
  let query = Query {
    families: &families,
    weight,
    style: Style::Italic,
    ..Default::default()
  };
  fontdb
    .query(&query)
    .and_then(|id| fontdb.face(id))
    .is_some_and(|face| face.style != Style::Normal)
}

/// The anchor point of a `<text>` element: its first `x`/`y` coordinates,
/// or those of its first positioned `<tspan>`.
#[cfg(not(target_arch = "wasm32"))]
fn text_anchor(text: resvg::usvg::roxmltree::Node) -> (f64, f64) {
  let coordinate = |name: &str| {
    text
      .descendants()
      .filter(resvg::usvg::roxmltree::Node::is_element)
      .find_map(|n| n.attribute(name))
      .and_then(|v| {
        v.split(|c: char| c.is_whitespace() || c == ',')
          .find(|s| !s.is_empty())
      })
      .and_then(|v| v.parse::<f64>().ok())
      .unwrap_or(0.0)
  };
  (coordinate("x"), coordinate("y"))
}

/// The family usvg gives a `<text>` that sets no `font-family` of its own.
///
/// Woxi emits a bare `<text>` for a `Graphics` `Text` without `FontFamily`
/// and expects it in its default sans-serif face (WL's default graphics
/// font is sans-serif too). usvg's own default is "Times New Roman", which
/// is installed on macOS and Windows, so such labels came out serif there.
pub const DEFAULT_SVG_FONT_FAMILY: &str = "Atkinson Hyperlegible Next";

/// usvg options for rendering a Woxi SVG with `fontdb`: every parse that
/// lays out text must go through this so unstyled text gets
/// [`DEFAULT_SVG_FONT_FAMILY`] rather than usvg's serif default.
#[cfg(not(target_arch = "wasm32"))]
pub fn svg_render_options(
  fontdb: Arc<resvg::usvg::fontdb::Database>,
) -> resvg::usvg::Options<'static> {
  resvg::usvg::Options {
    font_family: DEFAULT_SVG_FONT_FAMILY.to_string(),
    fontdb,
    font_resolver: font_resolver(),
    ..Default::default()
  }
}

/// usvg's font resolver with a fallback that keeps the text's style.
///
/// The face is picked by [`generic_fallback_font_selector`]; when the chosen
/// font lacks a glyph, the fallback face is picked by
/// [`same_style_fallback_selector`].
#[cfg(not(target_arch = "wasm32"))]
pub fn font_resolver() -> resvg::usvg::FontResolver<'static> {
  resvg::usvg::FontResolver {
    select_font: generic_fallback_font_selector(),
    select_fallback: same_style_fallback_selector(),
  }
}

/// The generic family a named font family belongs to, used as its stand-in
/// when the named face isn't installed: serif faces ("Times", "Georgia", …)
/// map to serif, typewriter faces ("Courier", "… Mono", …) to monospace, and
/// everything else — "Arial", "Helvetica", "Verdana", … — to sans-serif,
/// the kind of face Wolfram substitutes for a missing font.
#[cfg(not(target_arch = "wasm32"))]
pub fn generic_family_of(name: &str) -> resvg::usvg::FontFamily {
  use resvg::usvg::FontFamily;
  let lower = name.to_ascii_lowercase();
  const MONOSPACE: [&str; 6] = [
    "courier",
    "consolas",
    "menlo",
    "monaco",
    "inconsolata",
    "fixed",
  ];
  const SERIF: [&str; 12] = [
    "times",
    "georgia",
    "garamond",
    "palatino",
    "book antiqua",
    "cambria",
    "baskerville",
    "didot",
    "bodoni",
    "century schoolbook",
    "constantia",
    "minion",
  ];
  if lower.contains("mono") || MONOSPACE.iter().any(|m| lower.contains(m)) {
    FontFamily::Monospace
  } else if (lower.contains("serif") && !lower.contains("sans"))
    || SERIF.iter().any(|s| lower.contains(s))
  {
    FontFamily::Serif
  } else {
    FontFamily::SansSerif
  }
}

/// usvg's default font selection, except for what happens when none of the
/// requested families is installed.
///
/// usvg then always falls back to its serif face, so a `Graphics` `Text`
/// in `FontFamily -> "Arial"` came out in a serif face on a system without
/// Arial. This selector instead tries the generic family of each named
/// family (see [`generic_family_of`]) before that serif last resort.
#[cfg(not(target_arch = "wasm32"))]
pub fn generic_fallback_font_selector() -> resvg::usvg::FontSelectionFn<'static>
{
  use resvg::usvg::{FontFamily, FontStretch, FontStyle, fontdb};
  fn generic(family: &FontFamily) -> fontdb::Family<'_> {
    match family {
      FontFamily::Serif => fontdb::Family::Serif,
      FontFamily::SansSerif => fontdb::Family::SansSerif,
      FontFamily::Cursive => fontdb::Family::Cursive,
      FontFamily::Fantasy => fontdb::Family::Fantasy,
      FontFamily::Monospace => fontdb::Family::Monospace,
      FontFamily::Named(s) => fontdb::Family::Name(s),
    }
  }
  Box::new(|font, db| {
    let stand_ins: Vec<FontFamily> = font
      .families()
      .iter()
      .filter_map(|family| match family {
        FontFamily::Named(name) => Some(generic_family_of(name)),
        _ => None,
      })
      .collect();
    let mut families: Vec<fontdb::Family> = font
      .families()
      .iter()
      .chain(stand_ins.iter())
      .map(generic)
      .collect();
    families.push(fontdb::Family::Serif);
    let stretch = match font.stretch() {
      FontStretch::UltraCondensed => fontdb::Stretch::UltraCondensed,
      FontStretch::ExtraCondensed => fontdb::Stretch::ExtraCondensed,
      FontStretch::Condensed => fontdb::Stretch::Condensed,
      FontStretch::SemiCondensed => fontdb::Stretch::SemiCondensed,
      FontStretch::Normal => fontdb::Stretch::Normal,
      FontStretch::SemiExpanded => fontdb::Stretch::SemiExpanded,
      FontStretch::Expanded => fontdb::Stretch::Expanded,
      FontStretch::ExtraExpanded => fontdb::Stretch::ExtraExpanded,
      FontStretch::UltraExpanded => fontdb::Stretch::UltraExpanded,
    };
    let style = match font.style() {
      FontStyle::Normal => fontdb::Style::Normal,
      FontStyle::Italic => fontdb::Style::Italic,
      FontStyle::Oblique => fontdb::Style::Oblique,
    };
    db.query(&fontdb::Query {
      families: &families,
      weight: fontdb::Weight(font.weight()),
      stretch,
      style,
    })
  })
}

/// Whether the font face `id` has a glyph for `c`.
#[cfg(not(target_arch = "wasm32"))]
fn face_has_char(
  fontdb: &resvg::usvg::fontdb::Database,
  id: resvg::usvg::fontdb::ID,
  c: char,
) -> bool {
  fontdb
    .with_face_data(id, |data, index| {
      ttf_parser::Face::parse(data, index)
        .ok()
        .and_then(|face| face.glyph_index(c))
        .is_some()
    })
    .unwrap_or(false)
}

/// How well a fallback face's (slant, weight, width) matches the base
/// face's; lower is better.
#[cfg(not(target_arch = "wasm32"))]
pub fn fallback_face_rank(
  face: (
    resvg::usvg::fontdb::Style,
    u16,
    resvg::usvg::fontdb::Stretch,
  ),
  base: (
    resvg::usvg::fontdb::Style,
    u16,
    resvg::usvg::fontdb::Stretch,
  ),
) -> (bool, u16, bool) {
  (face.0 != base.0, face.1.abs_diff(base.1), face.2 != base.2)
}

/// Fallback face selection for characters missing from the requested
/// font (e.g. Greek letters, which the embedded Atkinson faces lack).
///
/// usvg's default selector takes the first face in the database that has
/// the character unless its style, weight *and* stretch all differ, and
/// when that face covers the whole text run, usvg reshapes the entire run
/// with it. A label like "at ρ = 0" could thus come out entirely in some
/// bold oblique system face. This selector instead prefers faces whose
/// style matches exactly, then the closest weight, then the same kind of
/// family (monospaced or proportional, serif or sans-serif), then the
/// same stretch.
#[cfg(not(target_arch = "wasm32"))]
pub fn same_style_fallback_selector()
-> resvg::usvg::FallbackSelectionFn<'static> {
  Box::new(|c, exclude_fonts, fontdb| {
    // Font metadata has no serif flag, so go by the family names
    // ("DejaVu Serif", "Noto Serif", but not "PT Sans Serif").
    let is_serif = |face: &resvg::usvg::fontdb::FaceInfo| {
      face
        .families
        .iter()
        .any(|(name, _)| name.contains("Serif") && !name.contains("Sans"))
    };
    let base = fontdb.face(*exclude_fonts.first()?)?;
    let (style, weight, stretch) = (base.style, base.weight, base.stretch);
    let (monospaced, serif) = (base.monospaced, is_serif(base));
    let mut candidates: Vec<_> = fontdb
      .faces()
      .filter(|face| !exclude_fonts.contains(&face.id))
      .map(|face| {
        let (slant, weight_diff, stretch_diff) = fallback_face_rank(
          (face.style, face.weight.0, face.stretch),
          (style, weight.0, stretch),
        );
        let rank = (
          slant,
          weight_diff,
          face.monospaced != monospaced,
          is_serif(face) != serif,
          stretch_diff,
        );
        (rank, face.id)
      })
      .collect();
    // Stable sort: ties keep the database order.
    candidates.sort_by_key(|(rank, _)| *rank);
    candidates
      .into_iter()
      .map(|(_, id)| id)
      .find(|&id| face_has_char(fontdb, id, c))
  })
}

/// Extract an SVG rendering of `expr` when it is a `Graphics`/`Graphics3D`
/// expression, evaluated or still a bare `FunctionCall`. Returns `None`
/// for anything else.
fn graphics_svg(expr: &Expr) -> Option<String> {
  match expr {
    Expr::Graphics { svg, .. } => Some(svg.clone()),
    // A symbolic `Graphics3D[…]` is drawn as the 3D scene it describes,
    // not read as 2D primitives (which leaves a blank raster).
    Expr::FunctionCall { name, .. } if name == "Graphics3D" => {
      match crate::functions::plot3d::render_graphics3d_call(expr.clone()) {
        Ok(Expr::Graphics { ref svg, .. }) => Some(svg.clone()),
        _ => None,
      }
    }
    Expr::FunctionCall { name, args } if name == "Graphics" => {
      match crate::functions::graphics::graphics_ast(args) {
        Ok(Expr::Graphics { ref svg, .. }) => Some(svg.clone()),
        _ => None,
      }
    }
    _ => None,
  }
}

/// `Style[g, …]` (possibly nested) around a `Graphics`/`Graphics3D` `g`.
#[cfg(not(target_arch = "wasm32"))]
fn is_styled_graphics(expr: &Expr) -> bool {
  match expr {
    Expr::FunctionCall { name, args }
      if name == "Style" && !args.is_empty() =>
    {
      matches!(&args[0], Expr::Graphics { .. })
        || matches!(&args[0], Expr::FunctionCall { name, .. }
          if name == "Graphics" || name == "Graphics3D")
        || is_styled_graphics(&args[0])
    }
    _ => false,
  }
}

/// Coerce a `Graphics`/`Graphics3D` expression into an `Image` by
/// rasterizing it, matching wolframscript's image-processing functions
/// (`ImageResize`, `ImageData`, `ImageAdjust`, ...), which transparently
/// accept graphics wherever an image is expected. Returns `None` for
/// anything that isn't a renderable graphics expression, or on the
/// wasm32 target where the SVG rasterizer is unavailable — callers fall
/// back to their existing `imginv` handling in that case.
pub(crate) fn coerce_graphics_to_image(expr: &Expr) -> Option<Expr> {
  #[cfg(target_arch = "wasm32")]
  {
    let _ = expr;
    None
  }
  #[cfg(not(target_arch = "wasm32"))]
  {
    let svg = crate::with_light_mode(|| graphics_svg(expr))?;
    rasterize_svg(&svg, 72.0).ok()
  }
}

/// The `ImageSize -> {w, h}` option among `opts` when it names an explicit
/// positive integer pixel size (a scalar width leaves the height to the
/// graphic's aspect ratio, which only affects display).
#[cfg(not(target_arch = "wasm32"))]
fn pixel_size_option(opts: &[Expr]) -> Option<Expr> {
  opts.iter().find_map(|opt| match opt {
    Expr::Rule {
      pattern,
      replacement,
    } if matches!(pattern.as_ref(), Expr::Identifier(n) if n == "ImageSize") => {
      match replacement.as_ref() {
        Expr::List(dims)
          if dims.len() == 2
            && dims.iter().all(|d| matches!(d, Expr::Integer(n) if *n > 0)) =>
        {
          Some(replacement.as_ref().clone())
        }
        _ => None,
      }
    }
    _ => None,
  })
}

/// Rasterize[expr] or Rasterize[expr, ImageResolution -> n]
/// Converts a Graphics, Grid, or other visual expression to a raster image.
#[cfg(not(target_arch = "wasm32"))]
pub fn rasterize_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  crate::with_light_mode(|| rasterize_on_white(args))
}

#[cfg(not(target_arch = "wasm32"))]
fn rasterize_on_white(args: &[Expr]) -> Result<Expr, InterpreterError> {
  // Rasterize[expr, elem, opts]: the element of the rasterization to give.
  if let Some(Expr::String(elem)) = args.get(1) {
    let mut rest = vec![args[0].clone()];
    rest.extend(args[2..].iter().cloned());
    let image = || rasterize_ast(&rest);
    let eval = |e: Expr| crate::evaluator::evaluate_expr_to_expr(&e);
    return match elem.as_str() {
      "Image" => image(),
      // The color channels as bytes.
      "Data" => eval(call(
        "ImageData",
        vec![
          call("RemoveAlphaChannel", vec![image()?]),
          Expr::String("Byte".into()),
        ],
      )),
      "RasterSize" => eval(call("ImageDimensions", vec![image()?])),
      // {width, height, baseline}: the extent in printer's points and the
      // baseline's distance from the top. Graphics sit on their center
      // (BaselinePosition -> Axis); a line of text or a formula on its
      // ascent, three quarters of the line height.
      "BoundingBox" => {
        let Expr::Image { width, height, .. } = rasterize_ast(&rest)? else {
          return Ok(Expr::Identifier("$Failed".into()));
        };
        let graphic = matches!(&args[0], Expr::Graphics { .. })
          || matches!(&args[0], Expr::FunctionCall { name, .. }
            if name == "Graphics" || name == "Graphics3D");
        let baseline = if graphic {
          height.div_ceil(2)
        } else {
          (0.75 * height as f64).round() as u32
        };
        Ok(Expr::List(
          vec![
            Expr::Integer(width as i128),
            Expr::Integer(height as i128),
            Expr::Integer(baseline as i128),
          ]
          .into(),
        ))
      }
      _ => {
        crate::emit_message(&crate::syntax::lay_out_quoted(
          format!(
            "Rasterize::elmntavl: \"{elem}\" is not an available element. \
           Possible elements include \"BoundingBox\", \"Data\", \
           \"Graphics\", \"RasterSize\", \"Regions\", and \"Image\"."
          ),
          elem,
        ));
        Ok(Expr::Identifier("$Failed".into()))
      }
    };
  }
  // Parse ImageResolution option. 72 dpi rasterizes one printer point
  // (one SVG unit) to one pixel.
  let mut dpi: f64 = 72.0;
  let mut explicit_resolution = false;
  for opt in &args[1..] {
    if let Expr::Rule {
      pattern,
      replacement,
    } = opt
      && let Expr::Identifier(k) = pattern.as_ref()
      && k == "ImageResolution"
    {
      match replacement.as_ref() {
        Expr::Integer(n) => dpi = *n as f64,
        Expr::Real(f) => dpi = *f,
        _ => continue,
      }
      explicit_resolution = true;
    }
  }

  // ImageSize -> w | {w, h} is the displayed size in printer's points; at
  // the default resolution the raster has that many pixels.
  let image_size = args[1..].iter().find_map(|opt| match opt {
    Expr::Rule {
      pattern,
      replacement,
    } if matches!(pattern.as_ref(), Expr::Identifier(n) if n == "ImageSize") => {
      let pixels = |e: &Expr| {
        crate::functions::math_ast::try_eval_to_f64(e)
          .filter(|v| v.is_finite() && *v > 0.0)
          .map(|v| ((v * dpi / 72.0).round() as u32).max(1))
      };
      match replacement.as_ref() {
        Expr::List(d) if d.len() == 2 => {
          Some((pixels(&d[0])?, Some(pixels(&d[1])?)))
        }
        Expr::List(_) => None,
        other => Some((pixels(other)?, None)),
      }
    }
    _ => None,
  });

  // An image is already raster data: an ImageSize resamples it to that
  // size, otherwise it is returned unchanged.
  if let Expr::Image { .. } = &args[0] {
    return match image_size {
      Some((w, h)) => {
        let size = match h {
          Some(h) => Expr::List(
            vec![Expr::Integer(w as i128), Expr::Integer(h as i128)].into(),
          ),
          None => Expr::Integer(w as i128),
        };
        image_resize_ast(&[args[0].clone(), size])
      }
      None => Ok(args[0].clone()),
    };
  }

  // Get SVG string from the expression
  let graphics = graphics_svg(&args[0]);
  // A styled graphic (`Style[Graphics[…], Antialiasing -> True]`) is still a
  // graphic: it fills an explicit raster like the bare graphic does, rather
  // than being laid out at its natural size like typeset content.
  let is_graphics = graphics.is_some() || is_styled_graphics(&args[0]);
  let svg_str = if let Some(svg) = graphics {
    svg
  } else {
    match &args[0] {
      Expr::FunctionCall { name, args: fargs } if name == "Grid" => {
        crate::functions::graphics::grid_svg_with_gaps(fargs, &[])?
      }
      Expr::FunctionCall { name, args: fargs } if name == "Column" => {
        crate::functions::graphics::column_to_svg(fargs).ok_or_else(|| {
          InterpreterError::EvaluationError(
            "Rasterize: failed to render Column".into(),
          )
        })?
      }
      // Anything else (strings, `Style`d text, formulas) renders the way
      // `ExportString[expr, "SVG"]` draws it.
      _ => crate::evaluator::dispatch::io_functions::expr_to_svg(&args[0]),
    }
  };

  // RasterSize -> w fixes the width (the height follows the aspect ratio);
  // RasterSize -> {w, h} fixes both.
  let raster_size = args[1..].iter().find_map(|opt| match opt {
    Expr::Rule {
      pattern,
      replacement,
    } if matches!(pattern.as_ref(), Expr::Identifier(n) if n == "RasterSize") => {
      match replacement.as_ref() {
        Expr::Integer(w) if *w > 0 => Some((*w as u32, None)),
        Expr::List(d) => match d.as_slice() {
          [Expr::Integer(w), Expr::Integer(h)] if *w > 0 && *h > 0 => {
            Some((*w as u32, Some(*h as u32)))
          }
          _ => None,
        },
        _ => None,
      }
    }
    _ => None,
  });
  // An explicit RasterSize wins; otherwise an ImageSize box holds the
  // drawing scaled to fit, centered, without distorting it.
  match (raster_size, image_size) {
    // Typeset content (text, formulas) is laid out at its own size: a
    // `w` x `h` raster is a pane around it, not a box it is stretched to
    // fill. Like WL, the content is drawn at 144 dpi (`ImageResolution`
    // when given) and centered in the raster, cropped if it overflows.
    (Some((w, Some(h))), _) if !is_graphics => {
      let pane_dpi = if explicit_resolution { dpi } else { 144.0 };
      rasterize_svg_with(
        &svg_str,
        pane_dpi,
        Some((w, Some(h))),
        RasterFit::Natural,
        None,
      )
    }
    // Without a RasterSize, typeset content keeps its natural size too,
    // centered in a canvas of the ImageSize (a scalar ImageSize fixes only
    // the width).
    (None, Some((w, h))) if !is_graphics => {
      let scale = dpi / 72.0;
      let canvas = (w as f64 / scale, h.map(|h| h as f64 / scale));
      rasterize_svg_with(&svg_str, dpi, None, RasterFit::Stretch, Some(canvas))
    }
    (None, Some(size)) => rasterize_svg_fit(&svg_str, dpi, size),
    _ => rasterize_svg_to(&svg_str, dpi, raster_size),
  }
}

/// How [`rasterize_svg_with`] places the drawing in an explicit `w` x `h`
/// raster.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Copy, PartialEq)]
enum RasterFit {
  /// Scaled independently along each axis to fill the raster exactly.
  Stretch,
  /// Scaled uniformly to fit inside, and centered.
  Contain,
  /// Kept at its size for the resolution, and centered.
  Natural,
}

/// Rasterize `svg_str` into a `w` x `h` pixel box (`h` following the aspect
/// ratio when absent), scaling the drawing uniformly to fit and centering
/// it on the white background.
#[cfg(not(target_arch = "wasm32"))]
fn rasterize_svg_fit(
  svg_str: &str,
  dpi: f64,
  (w, h): (u32, Option<u32>),
) -> Result<Expr, InterpreterError> {
  let Some(h) = h else {
    return rasterize_svg_to(svg_str, dpi, Some((w, None)));
  };
  rasterize_svg_with(svg_str, dpi, Some((w, Some(h))), RasterFit::Contain, None)
}

/// Rasterize an SVG string to an Expr::Image at the given DPI.
#[cfg(not(target_arch = "wasm32"))]
pub fn rasterize_svg(
  svg_str: &str,
  dpi: f64,
) -> Result<Expr, InterpreterError> {
  rasterize_svg_to(svg_str, dpi, None)
}

/// [`rasterize_svg`] at an explicit pixel size: `(w, None)` scales the
/// drawing to `w` pixels wide keeping its aspect ratio, `(w, Some(h))`
/// stretches it to exactly `w` x `h` (Rasterize's `RasterSize`).
#[cfg(not(target_arch = "wasm32"))]
fn rasterize_svg_to(
  svg_str: &str,
  dpi: f64,
  raster_size: Option<(u32, Option<u32>)>,
) -> Result<Expr, InterpreterError> {
  rasterize_svg_with(svg_str, dpi, raster_size, RasterFit::Stretch, None)
}

/// [`rasterize_svg_to`], where `fit` decides how the drawing is placed in
/// a `(w, Some(h))` raster. A `canvas` of `(w, h)` printer's points (`h`
/// defaulting to the drawing's height) places the drawing unscaled at the
/// center of a canvas of that size, cropping what overflows; the canvas is
/// what gets rasterized.
#[cfg(not(target_arch = "wasm32"))]
fn rasterize_svg_with(
  svg_str: &str,
  dpi: f64,
  raster_size: Option<(u32, Option<u32>)>,
  fit: RasterFit,
  canvas: Option<(f64, Option<f64>)>,
) -> Result<Expr, InterpreterError> {
  use std::sync::Arc as StdArc;

  let mut fontdb = resvg::usvg::fontdb::Database::new();
  // Load system fonts first so they're available as fallbacks for exotic
  // glyphs, then load embedded fonts and set generic-family mappings.
  // Order matters: load_system_fonts() resets the generic family aliases,
  // so our set_sans_serif_family() etc. must come *after* it.
  fontdb.load_system_fonts();
  load_embedded_fonts(&mut fontdb);

  let svg_str = &prepare_svg_text(svg_str, &fontdb);

  // Parse SVG
  let opt = svg_render_options(StdArc::new(fontdb));

  let tree = resvg::usvg::Tree::from_str(svg_str, &opt).map_err(|e| {
    InterpreterError::EvaluationError(format!(
      "Rasterize: SVG parse error: {e}"
    ))
  })?;

  // Compute output pixel dimensions scaled by DPI
  let svg_size = tree.size();
  // SVG units are printer points (1/72 inch), as in Wolfram Language:
  // `ImageSize -> 360` at `ImageResolution -> 144` is 720 pixels wide.
  let scale = dpi / 72.0;
  let (draw_w, draw_h) = (svg_size.width() as f64, svg_size.height() as f64);
  // The area that is rasterized, and where the drawing sits in it.
  let (svg_w, svg_h) = match canvas {
    Some((cw, ch)) => (cw, ch.unwrap_or(draw_h)),
    None => (draw_w, draw_h),
  };
  let (origin_x, origin_y) = ((svg_w - draw_w) / 2.0, (svg_h - draw_h) / 2.0);
  let (pix_w, pix_h, scale_x, scale_y) = match raster_size {
    Some((w, Some(h))) if fit == RasterFit::Contain => {
      let k = (w as f64 / svg_w).min(h as f64 / svg_h);
      (w, h, k, k)
    }
    Some((w, Some(h))) if fit == RasterFit::Natural => (w, h, scale, scale),
    Some((w, Some(h))) => (w, h, w as f64 / svg_w, h as f64 / svg_h),
    Some((w, None)) => {
      let k = w as f64 / svg_w;
      (w, ((svg_h * k).round() as u32).max(1), k, k)
    }
    // A canvas came from a whole-pixel ImageSize: keep that pixel size.
    None if canvas.is_some() => (
      ((svg_w * scale).round() as u32).max(1),
      ((svg_h * scale).round() as u32).max(1),
      scale,
      scale,
    ),
    None => (
      (svg_w * scale).ceil() as u32,
      (svg_h * scale).ceil() as u32,
      scale,
      scale,
    ),
  };

  // A resolution of zero or below still gives a pixel, as in
  // wolframscript (`ImageResolution -> -1` is a 1×1 image).
  let (pix_w, pix_h) = (pix_w.max(1), pix_h.max(1));

  // Create pixmap and fill with white background
  let mut pixmap =
    resvg::tiny_skia::Pixmap::new(pix_w, pix_h).ok_or_else(|| {
      InterpreterError::EvaluationError(
        "Rasterize: failed to create pixel buffer".into(),
      )
    })?;
  pixmap.fill(resvg::tiny_skia::Color::WHITE);

  // Render SVG into pixmap
  // A fitted drawing is centered in the leftover space.
  let (dx, dy) = (
    (pix_w as f64 - svg_w * scale_x) / 2.0,
    (pix_h as f64 - svg_h * scale_y) / 2.0,
  );
  let transform = resvg::tiny_skia::Transform::from_translate(
    origin_x as f32,
    origin_y as f32,
  )
  .post_scale(scale_x as f32, scale_y as f32)
  .post_translate(dx as f32, dy as f32);
  resvg::render(&tree, transform, &mut pixmap.as_mut());

  // The drawing sits on an opaque white background, so the alpha channel
  // carries nothing: like Wolfram's Rasterize the result is an RGB image.
  let rgba_data = pixmap.data();
  let data: Vec<f64> = rgba_data
    .as_chunks::<4>()
    .0
    .iter()
    .flat_map(|px| px[..3].iter().map(|&v| v as f64 / 255.0))
    .collect();

  Ok(Expr::Image {
    color_space: Some("RGB"),
    display_size: None,
    width: pix_w,
    height: pix_h,
    channels: 3,
    data: Arc::new(data),
    image_type: ImageType::Byte,
  })
}

/// Resolve a `Masking -> spec` option (as used by `ImageApply`) into a
/// per-pixel inclusion mask matching an image of `target_w` x
/// `target_h` pixels. Returns `None` for `All`/`None`/`Automatic`,
/// meaning "no restriction — apply everywhere".
///
/// `Image` masks are centered on the target the way wolframscript
/// centers an array/image region of interest; any channel with a
/// positive value marks the pixel included. `Graphics` masks are
/// rasterized directly to `target_w` x `target_h` and any pixel the
/// drawing touches (non-zero alpha) is included.
fn resolve_mask(
  mask_expr: &Expr,
  target_w: usize,
  target_h: usize,
) -> Result<Option<Vec<bool>>, InterpreterError> {
  match mask_expr {
    Expr::Identifier(s) if s == "All" || s == "None" || s == "Automatic" => {
      Ok(None)
    }
    Expr::Image {
      width,
      height,
      channels,
      data,
      ..
    } => {
      let mw = *width as usize;
      let mh = *height as usize;
      let mch = *channels as usize;
      let off_x = (target_w as i64 - mw as i64) / 2;
      let off_y = (target_h as i64 - mh as i64) / 2;
      let mut mask = vec![false; target_w * target_h];
      for my in 0..mh {
        for mx in 0..mw {
          let tx = mx as i64 + off_x;
          let ty = my as i64 + off_y;
          if tx < 0 || ty < 0 || tx >= target_w as i64 || ty >= target_h as i64
          {
            continue;
          }
          let base = (my * mw + mx) * mch;
          let positive = data[base..base + mch].iter().any(|&v| v > 0.0);
          if positive {
            mask[ty as usize * target_w + tx as usize] = true;
          }
        }
      }
      Ok(Some(mask))
    }
    Expr::Graphics { svg, .. } => {
      rasterize_mask_svg(svg, target_w as u32, target_h as u32).map(Some)
    }
    Expr::FunctionCall { name, .. }
      if name == "Graphics" || name == "Graphics3D" =>
    {
      match graphics_svg(mask_expr) {
        Some(svg) => {
          rasterize_mask_svg(&svg, target_w as u32, target_h as u32).map(Some)
        }
        None => Err(InterpreterError::EvaluationError(
          "ImageApply: could not render Masking graphics".into(),
        )),
      }
    }
    _ => Err(InterpreterError::EvaluationError(
      "ImageApply: unsupported Masking specification".into(),
    )),
  }
}

/// Rasterize a Graphics SVG to exactly `w` x `h` pixels on a transparent
/// canvas and report which pixels the drawing touched (alpha > 0),
/// matching wolframscript's "use positive raster values" rule for a
/// `Masking -> Graphics[...]` region of interest.
#[cfg(not(target_arch = "wasm32"))]
fn rasterize_mask_svg(
  svg_str: &str,
  w: u32,
  h: u32,
) -> Result<Vec<bool>, InterpreterError> {
  use std::sync::Arc as StdArc;

  let mut fontdb = resvg::usvg::fontdb::Database::new();
  fontdb.load_system_fonts();
  load_embedded_fonts(&mut fontdb);
  let svg_str = &prepare_svg_text(svg_str, &fontdb);
  let opt = svg_render_options(StdArc::new(fontdb));

  let tree = resvg::usvg::Tree::from_str(svg_str, &opt).map_err(|e| {
    InterpreterError::EvaluationError(format!(
      "ImageApply: mask SVG parse error: {e}"
    ))
  })?;

  let svg_size = tree.size();
  if svg_size.width() <= 0.0 || svg_size.height() <= 0.0 || w == 0 || h == 0 {
    return Err(InterpreterError::EvaluationError(
      "ImageApply: mask has zero size".into(),
    ));
  }

  let mut pixmap = resvg::tiny_skia::Pixmap::new(w, h).ok_or_else(|| {
    InterpreterError::EvaluationError(
      "ImageApply: failed to create mask pixel buffer".into(),
    )
  })?;
  // Left transparent (not filled): painted (non-zero alpha) pixels are
  // the mask region, unpainted pixels are excluded.
  let scale_x = w as f32 / svg_size.width();
  let scale_y = h as f32 / svg_size.height();
  let transform = resvg::tiny_skia::Transform::from_scale(scale_x, scale_y);
  resvg::render(&tree, transform, &mut pixmap.as_mut());

  let rgba_data = pixmap.data();
  let mut mask = vec![false; (w * h) as usize];
  for i in 0..(w * h) as usize {
    mask[i] = rgba_data[i * 4 + 3] > 0;
  }
  Ok(mask)
}

#[cfg(target_arch = "wasm32")]
fn rasterize_mask_svg(
  _svg_str: &str,
  _w: u32,
  _h: u32,
) -> Result<Vec<bool>, InterpreterError> {
  Err(InterpreterError::EvaluationError(
    "ImageApply: Masking with a Graphics region is unavailable on this \
     target"
      .into(),
  ))
}

/// Export an Expr::Image to a file
#[cfg(not(target_arch = "wasm32"))]
pub fn export_image(
  path: &str,
  width: u32,
  height: u32,
  channels: u8,
  data: &[f64],
) -> Result<(), InterpreterError> {
  let dyn_img = expr_to_dynamic_image(width, height, channels, data);
  dyn_img.save(path).map_err(|e| {
    InterpreterError::EvaluationError(format!(
      "Export: cannot save \"{path}\": {e}"
    ))
  })
}

/// One frame of an animated GIF: an Expr::Image plus a per-frame delay
/// in hundredths of a second (GIF's native unit).
#[cfg(not(target_arch = "wasm32"))]
pub struct GifFrame {
  pub image: image::RgbaImage,
  pub delay_hundredths: u16,
}

/// Encode a list of frames as an animated GIF and write it to `path`.
/// Frames must all have the same dimensions; if they don't, all frames
/// are resized to the dimensions of the first frame (canvas-pasted to
/// preserve aspect, smaller frames padded with white).
#[cfg(not(target_arch = "wasm32"))]
pub fn export_animated_gif(
  path: &str,
  frames: Vec<GifFrame>,
) -> Result<(), InterpreterError> {
  use image::Delay;
  use image::Frame;
  use image::codecs::gif::{GifEncoder, Repeat};
  use std::fs::File;
  use std::time::Duration;

  if frames.is_empty() {
    return Err(InterpreterError::EvaluationError(
      "Export: animated GIF requires at least one frame".into(),
    ));
  }

  let (canvas_w, canvas_h) = frames[0].image.dimensions();

  let file = File::create(crate::vfs::resolve(path)).map_err(|e| {
    InterpreterError::EvaluationError(format!(
      "Export: cannot save \"{path}\": {e}"
    ))
  })?;
  let mut encoder = GifEncoder::new(file);
  encoder.set_repeat(Repeat::Infinite).map_err(|e| {
    InterpreterError::EvaluationError(format!("Export: GIF encode error: {e}"))
  })?;

  for f in frames {
    let img = if f.image.dimensions() == (canvas_w, canvas_h) {
      f.image
    } else {
      // Pad/crop onto a white canvas of the target size, top-left aligned.
      let mut canvas = image::RgbaImage::from_pixel(
        canvas_w,
        canvas_h,
        image::Rgba([255, 255, 255, 255]),
      );
      let (fw, fh) = f.image.dimensions();
      let copy_w = fw.min(canvas_w);
      let copy_h = fh.min(canvas_h);
      for y in 0..copy_h {
        for x in 0..copy_w {
          canvas.put_pixel(x, y, *f.image.get_pixel(x, y));
        }
      }
      canvas
    };

    let delay = Delay::from_saturating_duration(Duration::from_millis(
      (f.delay_hundredths as u64) * 10,
    ));
    let frame = Frame::from_parts(img, 0, 0, delay);
    encoder.encode_frame(frame).map_err(|e| {
      InterpreterError::EvaluationError(format!(
        "Export: GIF encode error: {e}"
      ))
    })?;
  }

  Ok(())
}

/// The pixel dimensions named by a `ConstantImage`/`RandomImage` size
/// argument: one positive integer for a square, or `{width, height}`.
/// `None` after reporting `<head>::bddim`, which is what a dimension that
/// is not a positive integer earns — a zero one used to reach the PNG
/// encoder and abort.
fn positive_image_dimensions(head: &str, spec: &Expr) -> Option<(u32, u32)> {
  let positive = |e: &Expr| match e {
    Expr::Integer(n) if *n >= 1 => u32::try_from(*n).ok(),
    _ => None,
  };
  let dimensions = match spec {
    Expr::List(dims) if dims.len() == 2 => {
      match (positive(&dims[0]), positive(&dims[1])) {
        (Some(w), Some(h)) => Some((w, h)),
        _ => None,
      }
    }
    other => positive(other).map(|s| (s, s)),
  };
  if dimensions.is_none() {
    crate::emit_message(&crate::syntax::format_message_pieces(&[
crate::syntax::MessagePiece::Text(format!("{head}::bddim: The specified dimensions ")),
crate::syntax::MessagePiece::Expr(spec),
crate::syntax::MessagePiece::Text(" should be a positive integer or a list of positive integers for every spatial dimension.".to_string()),
]));
  }
  dimensions
}

/// ConstantImage[val, {w, h}] - Create a constant image
/// val can be a number (grayscale) or a color (Red, RGBColor[r,g,b], etc.)
pub fn constant_image_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.is_empty() || args.len() > 2 {
    return Err(InterpreterError::EvaluationError(
      "ConstantImage expects 1 or 2 arguments".into(),
    ));
  }

  let (w, h) = if args.len() == 2 {
    let Some(dimensions) = positive_image_dimensions("ConstantImage", &args[1])
    else {
      return Ok(unevaluated("ConstantImage", args));
    };
    dimensions
  } else {
    (150u32, 150u32)
  };

  // Determine the color value(s)
  // A value that is no number, list of numbers or color is `::bdarg`.
  let Ok((channels, pixel)) = resolve_color_value(&args[0]) else {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "ConstantImage::bdarg: The argument ",
      &args[0],
      " should be a machine-sized \
       number, a list of machine-sized numbers or a valid color directive.",
    ));
    return Ok(unevaluated("ConstantImage", args));
  };

  let len = (w as usize) * (h as usize) * (channels as usize);
  let data: Vec<f64> = pixel.iter().cycle().take(len).copied().collect();

  Ok(Expr::Image {
    // A constant color image is tagged RGB; a gray level stays Automatic.
    color_space: (channels >= 3).then_some("RGB"),
    display_size: None,
    width: w,
    height: h,
    channels,
    data: Arc::new(data),
    image_type: ImageType::Real32,
  })
}

/// Resolve a color expression to (channels, pixel_values)
fn resolve_color_value(
  expr: &Expr,
) -> Result<(u8, Vec<f64>), InterpreterError> {
  match expr {
    // Scalar → grayscale
    Expr::Integer(n) => Ok((1, vec![*n as f64])),
    Expr::Real(f) => Ok((1, vec![*f])),
    // Rational[n, d]
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      let n = expr_to_f64(&args[0])?;
      let d = expr_to_f64(&args[1])?;
      Ok((1, vec![n / d]))
    }
    // RGBColor[r, g, b]
    Expr::FunctionCall { name, args }
      if name == "RGBColor" && args.len() == 3 =>
    {
      let r = expr_to_f64(&args[0])?;
      let g = expr_to_f64(&args[1])?;
      let b = expr_to_f64(&args[2])?;
      Ok((3, vec![r, g, b]))
    }
    // GrayLevel[g]
    Expr::FunctionCall { name, args }
      if name == "GrayLevel" && args.len() == 1 =>
    {
      let g = expr_to_f64(&args[0])?;
      Ok((1, vec![g]))
    }
    // Named color (Red, Blue, etc.)
    Expr::Identifier(name) => {
      if let Some(color_expr) = crate::evaluator::named_color_expr(name) {
        resolve_color_value(&color_expr)
      } else {
        Err(InterpreterError::EvaluationError(format!(
          "ConstantImage: unknown color \"{name}\""
        )))
      }
    }
    _ => Err(InterpreterError::EvaluationError(format!(
      "ConstantImage: unsupported value {}",
      expr_to_string(expr)
    ))),
  }
}

// ─────────────────────────────────────────────────────────────────────────
//  ColorDistance — distance between two colors in CIE LAB color space.
//
//  Wolfram Language uses the sRGB → D50 XYZ → CIE LAB pipeline (Bradford
//  chromatic adaptation) and reports LAB components scaled to [0, 1] (i.e.
//  the standard 0..100 L value divided by 100). The default
//  DistanceFunction is the Euclidean distance in that scaled LAB space —
//  which matches the CIE76 definition divided by 100.
// ─────────────────────────────────────────────────────────────────────────

/// Convert an sRGB component in `[0, 1]` to its linear-light value.
fn srgb_to_linear(c: f64) -> f64 {
  if c <= 0.04045 {
    c / 12.92
  } else {
    ((c + 0.055) / 1.055).powf(2.4)
  }
}

/// Linear-light sRGB → CIE XYZ under a D50 illuminant. The coefficients
/// match Wolfram's internal sRGB → D50 conversion (Bradford chromatic
/// adaptation), so `ColorConvert[Red, "XYZ"]` lines up to f64 precision.
const LINEAR_RGB_TO_XYZ_D50: [[f64; 3]; 3] = [
  [
    0.43602191242669813,
    0.38510884137388846,
    0.14308124062061284,
  ],
  [0.22247517260243593, 0.7169066111623497, 0.06061821623521406],
  [
    0.013928134067434789,
    0.09710156693979348,
    0.7141585835116003,
  ],
];

/// Convert linear-light sRGB `(r, g, b)` (each in `[0, 1]`) to CIE XYZ
/// under a D50 illuminant.
fn linear_rgb_to_xyz_d50(r: f64, g: f64, b: f64) -> (f64, f64, f64) {
  mat3_apply(&LINEAR_RGB_TO_XYZ_D50, (r, g, b))
}

/// Multiply the column vector `v` by the 3×3 matrix `m`.
fn mat3_apply(m: &[[f64; 3]; 3], v: (f64, f64, f64)) -> (f64, f64, f64) {
  let (a, b, c) = v;
  (
    m[0][0] * a + m[0][1] * b + m[0][2] * c,
    m[1][0] * a + m[1][1] * b + m[1][2] * c,
    m[2][0] * a + m[2][1] * b + m[2][2] * c,
  )
}

/// Invert a 3×3 matrix by cofactors. Every matrix inverted here is a
/// fixed, well-conditioned color-space matrix, so a singular input can
/// only mean a typo in a constant — hence the panic rather than an
/// `Option` the callers would have to thread through.
fn mat3_inverse(m: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
  let c = |r: usize, k: usize| -> f64 {
    let rows: Vec<usize> = (0..3).filter(|&i| i != r).collect();
    let cols: Vec<usize> = (0..3).filter(|&i| i != k).collect();
    let minor = m[rows[0]][cols[0]] * m[rows[1]][cols[1]]
      - m[rows[0]][cols[1]] * m[rows[1]][cols[0]];
    if (r + k).is_multiple_of(2) {
      minor
    } else {
      -minor
    }
  };
  let det = m[0][0] * c(0, 0) + m[0][1] * c(0, 1) + m[0][2] * c(0, 2);
  assert!(det != 0.0, "singular color-space matrix");
  // The inverse is the transposed cofactor matrix over the determinant.
  let mut out = [[0.0; 3]; 3];
  for (r, row) in out.iter_mut().enumerate() {
    for (k, cell) in row.iter_mut().enumerate() {
      *cell = c(k, r) / det;
    }
  }
  out
}

/// Apply the LAB f-function: cube root above the linear-region cutoff,
/// affine continuation below.
fn lab_f(t: f64) -> f64 {
  // delta = 6/29, delta^3 = 216/24389.
  const DELTA3: f64 = 216.0 / 24389.0;
  if t > DELTA3 {
    t.cbrt()
  } else {
    t * (24389.0 / 27.0 / 116.0) + 16.0 / 116.0
  }
}

/// Convert sRGB `(r, g, b)` (each in `[0, 1]`) to Wolfram-style LAB
/// `(L, a, b)` where every component is divided by 100 — i.e. L is in
/// `[0, 1]` for typical inputs.
fn srgb_to_lab(r: f64, g: f64, b: f64) -> (f64, f64, f64) {
  let r_lin = srgb_to_linear(r);
  let g_lin = srgb_to_linear(g);
  let b_lin = srgb_to_linear(b);
  let (x, y, z) = linear_rgb_to_xyz_d50(r_lin, g_lin, b_lin);
  // D50 reference white. The constants below match Wolfram's internal
  // reference white to f64 precision (reverse-engineered from
  // `ColorConvert[Red, "Lab"]`); they sit a few ulp away from the
  // ICC-rounded `(0.96422, 0.82521)` values.
  let xn = 0.9642119944211995;
  let yn = 1.0;
  let zn = 0.8251882845188289;
  let fx = lab_f(x / xn);
  let fy = lab_f(y / yn);
  let fz = lab_f(z / zn);
  let l = 116.0 * fy - 16.0;
  let a = 500.0 * (fx - fy);
  let b_star = 200.0 * (fy - fz);
  (l / 100.0, a / 100.0, b_star / 100.0)
}

/// CIE XYZ under a D50 illuminant → gamma-encoded sRGB, the inverse of
/// `linear_rgb_to_xyz_d50` followed by `srgb_to_linear`.
fn xyz_d50_to_srgb(x: f64, y: f64, z: f64) -> (f64, f64, f64) {
  let (r, g, b) = mat3_apply(&mat3_inverse(&LINEAR_RGB_TO_XYZ_D50), (x, y, z));
  (linear_to_srgb(r), linear_to_srgb(g), linear_to_srgb(b))
}

/// Wolfram-style scaled LAB (each component divided by 100) → sRGB, the
/// inverse of [`srgb_to_lab`].
fn lab_to_srgb(l: f64, a: f64, b: f64) -> (f64, f64, f64) {
  // The inverse of `lab_f`: a cube above the cutoff, affine below.
  fn lab_f_inverse(t: f64) -> f64 {
    const DELTA: f64 = 6.0 / 29.0;
    if t > DELTA {
      t * t * t
    } else {
      3.0 * DELTA * DELTA * (t - 4.0 / 29.0)
    }
  }
  let fy = (100.0 * l + 16.0) / 116.0;
  let fx = fy + 100.0 * a / 500.0;
  let fz = fy - 100.0 * b / 200.0;
  // The D50 reference white of `srgb_to_lab`.
  let x = 0.9642119944211995 * lab_f_inverse(fx);
  let y = lab_f_inverse(fy);
  let z = 0.8251882845188289 * lab_f_inverse(fz);
  xyz_d50_to_srgb(x, y, z)
}

/// Wolfram-style scaled LUV (each component divided by 100, D50 white) →
/// sRGB.
fn luv_to_srgb(l: f64, u: f64, v: f64) -> (f64, f64, f64) {
  let (l, u, v) = (100.0 * l, 100.0 * u, 100.0 * v);
  if l <= 0.0 {
    return xyz_d50_to_srgb(0.0, 0.0, 0.0);
  }
  const KAPPA: f64 = 24389.0 / 27.0;
  let y = if l > 8.0 {
    ((l + 16.0) / 116.0).powi(3)
  } else {
    l / KAPPA
  };
  let (xn, zn) = (0.9642119944211995, 0.8251882845188289);
  let denom = xn + 15.0 + 3.0 * zn;
  let (un, vn) = (4.0 * xn / denom, 9.0 / denom);
  let up = u / (13.0 * l) + un;
  let vp = v / (13.0 * l) + vn;
  let x = y * 9.0 * up / (4.0 * vp);
  let z = y * (12.0 - 3.0 * up - 20.0 * vp) / (4.0 * vp);
  xyz_d50_to_srgb(x, y, z)
}

/// Resolve any color expression (named, RGBColor, GrayLevel, etc.) to
/// scaled LAB. Returns `None` if the expression is not a color.
fn color_to_lab(expr: &Expr) -> Option<(f64, f64, f64)> {
  let color = crate::functions::graphics::parse_color(expr)?;
  Some(srgb_to_lab(color.r, color.g, color.b))
}

/// Convert a linear-light sRGB component back to its gamma-encoded value —
/// the inverse of [`srgb_to_linear`].
fn linear_to_srgb(c: f64) -> f64 {
  if c <= 0.0031308 {
    c * 12.92
  } else {
    1.055 * c.powf(1.0 / 2.4) - 0.055
  }
}

/// The Bradford cone-response matrix, XYZ → LMS. Chromatic adaptation
/// scales each LMS component independently, which is what makes a
/// reference color map onto a target one without wrecking the rest of the
/// palette.
const XYZ_TO_LMS_BRADFORD: [[f64; 3]; 3] = [
  [0.8951, 0.2664, -0.1614],
  [-0.7502, 1.7135, 0.0367],
  [0.0389, -0.0685, 1.0296],
];

/// sRGB `(r, g, b)` in `[0, 1]` → Bradford LMS cone responses.
fn srgb_to_lms(r: f64, g: f64, b: f64) -> (f64, f64, f64) {
  let xyz = linear_rgb_to_xyz_d50(
    srgb_to_linear(r),
    srgb_to_linear(g),
    srgb_to_linear(b),
  );
  mat3_apply(&XYZ_TO_LMS_BRADFORD, xyz)
}

/// ColorBalance[img, ref] / ColorBalance[img, ref -> target] /
/// ColorBalance[img, ref, target] — white balancing by von Kries
/// chromatic adaptation, Wolfram's default `Method -> "LMSScaling"`.
///
/// Every pixel is taken into Bradford LMS cone space, each of the three
/// cone responses is scaled by `target / ref` in that same space, and the
/// result comes back to sRGB clipped to `[0, 1]`.
///
/// The two cone responses being divided are those of the *chromaticities*
/// of the reference and the target — each color's XYZ normalized to
/// `Y = 1` — so the adaptation changes the color cast without changing how
/// bright the picture is. That is why `ColorBalance[img, Green]` sends
/// green not to white but to the gray of green's own luminance, and why a
/// neutral gray comes back magenta.
///
/// A single-channel image is taken up to RGB first, so a grayscale picture
/// comes back colored; an alpha channel rides along untouched. The
/// automatic `ColorBalance[img]` form, which has to *estimate* the
/// reference from the image, is not implemented and stays unevaluated.
pub fn color_balance_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unevaluated = || unevaluated("ColorBalance", args);
  let Expr::Image {
    color_space,
    display_size: _,
    width,
    height,
    channels,
    data,
    image_type,
  } = &args[0]
  else {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "ColorBalance::imginv: Expecting an image or graphics instead of ",
      &args[0],
      ".",
    ));
    return Ok(unevaluated());
  };

  // Resolve the reference → target pair from the three accepted spellings.
  let white = call(
    "RGBColor",
    vec![Expr::Integer(1), Expr::Integer(1), Expr::Integer(1)],
  );
  let (source_expr, target_expr) = match args.len() {
    2 => match &args[1] {
      Expr::Rule {
        pattern,
        replacement,
      } => (pattern.as_ref().clone(), replacement.as_ref().clone()),
      other => (other.clone(), white),
    },
    3 => (args[1].clone(), args[2].clone()),
    _ => return Ok(unevaluated()),
  };
  let (Some(source), Some(target)) = (
    crate::functions::graphics::parse_color(&source_expr),
    crate::functions::graphics::parse_color(&target_expr),
  ) else {
    return Ok(unevaluated());
  };

  let (Some((sl, sm, ss)), Some((tl, tm, ts))) = (
    chromaticity_lms(source.r, source.g, source.b),
    chromaticity_lms(target.r, target.g, target.b),
  ) else {
    // A reference with no luminance (black) has no chromaticity to adapt
    // away from, so there is nothing to do.
    return Ok(unevaluated());
  };
  if sl <= 0.0 || sm <= 0.0 || ss <= 0.0 {
    return Ok(unevaluated());
  }
  let gains = (tl / sl, tm / sm, ts / ss);

  // A grayscale picture has no color channels to rebalance, but the
  // balancing gives it some: wolframscript takes it up to RGB first.
  let ch = (*channels as usize).max(3);
  let pixels = *width as usize * *height as usize;
  let mut new_data = if (*channels as usize) < 3 {
    let mut expanded = Vec::with_capacity(pixels * 3);
    for i in 0..pixels {
      let gray = data[i * *channels as usize];
      expanded.extend_from_slice(&[gray, gray, gray]);
    }
    expanded
  } else {
    data.as_ref().clone()
  };
  let color_space = if (*channels as usize) < 3 {
    Some("RGB")
  } else {
    *color_space
  };

  let lms_to_xyz = mat3_inverse(&XYZ_TO_LMS_BRADFORD);
  let xyz_to_linear_rgb = mat3_inverse(&LINEAR_RGB_TO_XYZ_D50);
  for i in 0..pixels {
    let base = i * ch;
    let (l, m, s) =
      srgb_to_lms(new_data[base], new_data[base + 1], new_data[base + 2]);
    let adapted = (l * gains.0, m * gains.1, s * gains.2);
    let (r, g, b) =
      mat3_apply(&xyz_to_linear_rgb, mat3_apply(&lms_to_xyz, adapted));
    new_data[base] = linear_to_srgb(r).clamp(0.0, 1.0);
    new_data[base + 1] = linear_to_srgb(g).clamp(0.0, 1.0);
    new_data[base + 2] = linear_to_srgb(b).clamp(0.0, 1.0);
  }
  Ok(Expr::Image {
    color_space,
    display_size: None,
    width: *width,
    height: *height,
    channels: ch as u8,
    data: Arc::new(new_data),
    image_type: *image_type,
  })
}

/// The Bradford cone responses of a color's *chromaticity* — its XYZ
/// normalized to `Y = 1`. Dividing one of these by another is the gain
/// that changes a color cast without changing the brightness. `None` for
/// a color with no luminance at all.
fn chromaticity_lms(r: f64, g: f64, b: f64) -> Option<(f64, f64, f64)> {
  let (x, y, z) = linear_rgb_to_xyz_d50(
    srgb_to_linear(r),
    srgb_to_linear(g),
    srgb_to_linear(b),
  );
  if y <= 0.0 {
    return None;
  }
  Some(mat3_apply(&XYZ_TO_LMS_BRADFORD, (x / y, 1.0, z / y)))
}

/// ColorDistance[c1, c2] — Euclidean distance between two colors in
/// (Wolfram-scaled) CIE LAB space. The optional
/// `DistanceFunction -> f` rule applies a custom function to the LAB
/// triples instead of the default Euclidean norm.
/// ColorReplace[image, c -> r], ColorReplace[image, {c1 -> r1, …}],
/// ColorReplace[image, c] and a trailing distance `d` (default 0.1).
///
/// A pixel takes the replacement of the first rule whose color lies within
/// `d` of it. Distance is Euclidean in the image's own channels, with the
/// pixel read at single precision and the bound scaled by the channel
/// count — `0.1` lets an RGB pixel within `0.3` of the color through, a
/// grayscale one within `0.1`, as wolframscript decides it. The match is
/// strict, so `d = 0` replaces nothing. Replacement colors are stored as
/// bytes (`GrayLevel[0.5]` becomes `128/255`); a bare color makes the
/// matching pixels transparent instead. A grayscale image stays grayscale
/// when every replacement is a `GrayLevel`, and the result is a Byte image
/// for Bit and Byte input and a Real32 image otherwise.
pub fn color_replace_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let Expr::Image {
    width,
    height,
    channels,
    data,
    image_type,
    ..
  } = &args[0]
  else {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "ColorReplace::imginv: Expecting an image or graphics instead of ",
      &args[0],
      ".",
    ));
    return Ok(unevaluated("ColorReplace", args));
  };
  let src_ch = *channels as usize;
  // Images with an alpha channel are not handled.
  if src_ch != 1 && src_ch != 3 {
    return Ok(unevaluated("ColorReplace", args));
  }
  let distance = match args.get(2) {
    None => 0.1,
    Some(d) => match crate::functions::math_ast::try_eval_to_f64(d) {
      Some(v) if v >= 0.0 => v,
      _ => return Ok(unevaluated("ColorReplace", args)),
    },
  };
  let is_gray = |e: &Expr| matches!(e, Expr::FunctionCall { name, .. } if name == "GrayLevel");
  // (target, replacement); `None` replaces with transparency.
  let specs: Vec<(&Expr, Option<&Expr>)> = match &args[1] {
    Expr::Rule {
      pattern,
      replacement,
    } => vec![(pattern.as_ref(), Some(replacement.as_ref()))],
    Expr::List(items) => {
      let mut specs = Vec::with_capacity(items.len());
      for item in items {
        match item {
          Expr::Rule {
            pattern,
            replacement,
          } => specs.push((pattern.as_ref(), Some(replacement.as_ref()))),
          _ => return Ok(unevaluated("ColorReplace", args)),
        }
      }
      specs
    }
    color => vec![(color, None)],
  };
  let mut rules: Vec<(Vec<f64>, Option<crate::functions::graphics::Color>)> =
    Vec::with_capacity(specs.len());
  for (target, replacement) in &specs {
    let Some(t) = crate::functions::graphics::parse_color(target) else {
      return Ok(unevaluated("ColorReplace", args));
    };
    let target = if src_ch == 1 {
      vec![if is_gray(target) {
        t.r
      } else {
        0.299 * t.r + 0.587 * t.g + 0.114 * t.b
      }]
    } else {
      vec![t.r, t.g, t.b]
    };
    let replacement = match replacement {
      None => None,
      Some(r) => match crate::functions::graphics::parse_color(r) {
        Some(c) => Some(c),
        None => return Ok(unevaluated("ColorReplace", args)),
      },
    };
    rules.push((target, replacement));
  }
  let gray_out =
    src_ch == 1 && specs.iter().all(|(_, r)| r.is_none_or(is_gray));
  let alpha_out = rules.iter().any(|(_, r)| r.is_none_or(|c| c.a < 1.0));
  let color_ch = if gray_out { 1 } else { 3 };
  let out_ch = color_ch + usize::from(alpha_out);
  let byte = |v: f64| (v.clamp(0.0, 1.0) * 255.0).round() / 255.0;
  let bound = distance * src_ch as f64;
  let pixels = (*width as usize) * (*height as usize);
  let mut out = Vec::with_capacity(pixels * out_ch);
  for p in 0..pixels {
    let px: Vec<f64> = data[p * src_ch..(p + 1) * src_ch]
      .iter()
      .map(|v| *v as f32 as f64)
      .collect();
    let hit = rules.iter().find(|(target, _)| {
      px.iter()
        .zip(target)
        .map(|(a, b)| (a - b) * (a - b))
        .sum::<f64>()
        .sqrt()
        < bound
    });
    let color: Vec<f64> = match hit {
      Some((_, Some(c))) if gray_out => vec![byte(c.r)],
      Some((_, Some(c))) => vec![byte(c.r), byte(c.g), byte(c.b)],
      _ if color_ch == src_ch => px.clone(),
      _ => vec![px[0]; 3],
    };
    out.extend(color);
    if alpha_out {
      out.push(match hit {
        Some((_, Some(c))) => byte(c.a),
        Some((_, None)) => 0.0,
        None => 1.0,
      });
    }
  }
  Ok(Expr::Image {
    color_space: None,
    display_size: None,
    width: *width,
    height: *height,
    channels: out_ch as u8,
    data: Arc::new(out),
    image_type: if matches!(image_type, ImageType::Bit | ImageType::Byte) {
      ImageType::Byte
    } else {
      ImageType::Real32
    },
  })
}

pub fn color_distance_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  // `ColorDistance[c]` stays as it is; no arguments is `argrx`, and a
  // surplus argument that is no option `nonopt`.
  match args.len() {
    0 => {
      crate::emit_message(
        "ColorDistance::argrx: ColorDistance called with 0 arguments; 2 \
         arguments are expected.",
      );
      return Ok(unevaluated("ColorDistance", args));
    }
    1 => return Ok(unevaluated("ColorDistance", args)),
    _ => {}
  }
  if let Some(culprit) = args[2..]
    .iter()
    .rev()
    .find(|a| !matches!(a, Expr::Rule { .. } | Expr::RuleDelayed { .. }))
  {
    use crate::syntax::MessagePiece;
    let held = unevaluated("ColorDistance", args);
    crate::emit_message(&crate::syntax::format_message_pieces(&[
      MessagePiece::Text(
        "ColorDistance::nonopt: Options expected (instead of ".to_string(),
      ),
      MessagePiece::Expr(culprit),
      MessagePiece::Text(") beyond position 2 in ".to_string()),
      MessagePiece::Expr(&held),
      MessagePiece::Text(
        ". An option must be a rule or a list of rules.".to_string(),
      ),
    ]));
    return Ok(held);
  }

  // Extract optional `DistanceFunction -> spec` from the trailing args.
  let mut distance_fn: Option<Expr> = None;
  for a in &args[2..] {
    if let Expr::Rule {
      pattern,
      replacement,
    } = a
      && matches!(pattern.as_ref(), Expr::Identifier(s) if s == "DistanceFunction")
    {
      distance_fn = Some(replacement.as_ref().clone());
    } else if let Expr::FunctionCall { name, args: ra } = a
      && (name == "Rule" || name == "RuleDelayed")
      && ra.len() == 2
      && matches!(&ra[0], Expr::Identifier(s) if s == "DistanceFunction")
    {
      distance_fn = Some(ra[1].clone());
    }
  }

  // Each side is a color or a list of them, and two lists match in length;
  // anything else is `invarg`, as in wolframscript.
  let side_ok = |e: &Expr| match e {
    Expr::List(items) => items.iter().all(|c| color_to_lab(c).is_some()),
    other => color_to_lab(other).is_some(),
  };
  let lengths_match = match (&args[0], &args[1]) {
    (Expr::List(a), Expr::List(b)) => a.len() == b.len(),
    _ => true,
  };
  if !side_ok(&args[0]) || !side_ok(&args[1]) || !lengths_match {
    use crate::syntax::MessagePiece;
    crate::emit_message(&crate::syntax::format_message_pieces(&[
      MessagePiece::Text("ColorDistance::invarg: ".to_string()),
      MessagePiece::Expr(&args[0]),
      MessagePiece::Text(" and ".to_string()),
      MessagePiece::Expr(&args[1]),
      MessagePiece::Text(
        " should be two valid color directives, images or lists of objects \
         with the same dimensions."
          .to_string(),
      ),
    ]));
    return Ok(unevaluated("ColorDistance", args));
  }
  // A list against one color measures each of its colors.
  match (&args[0], &args[1]) {
    (Expr::List(items), single) | (single, Expr::List(items))
      if !matches!(single, Expr::List(_)) =>
    {
      let list_first = matches!(&args[0], Expr::List(_));
      let mut results = Vec::with_capacity(items.len());
      for c in items {
        let mut sub_args = if list_first {
          vec![c.clone(), single.clone()]
        } else {
          vec![single.clone(), c.clone()]
        };
        sub_args.extend(args[2..].iter().cloned());
        results.push(color_distance_ast(&sub_args)?);
      }
      return Ok(Expr::List(results.into()));
    }
    _ => {}
  }

  // Broadcast: when both color arguments are equal-length lists,
  // apply ColorDistance pairwise. wolframscript:
  //   ColorDistance[{Red, Blue}, {Green, Yellow}, opts] →
  //   {ColorDistance[Red, Green, opts], ColorDistance[Blue, Yellow, opts]}
  if let (Expr::List(items1), Expr::List(items2)) = (&args[0], &args[1])
    && items1.len() == items2.len()
  {
    let mut results = Vec::with_capacity(items1.len());
    for (c1, c2) in items1.iter().zip(items2.iter()) {
      let mut sub_args = vec![c1.clone(), c2.clone()];
      sub_args.extend(args[2..].iter().cloned());
      results.push(color_distance_ast(&sub_args)?);
    }
    return Ok(Expr::List(results.into()));
  }

  let lab1 = color_to_lab(&args[0]).ok_or_else(|| {
    InterpreterError::EvaluationError(format!(
      "ColorDistance: unsupported color {}",
      expr_to_string(&args[0])
    ))
  })?;
  let lab2 = color_to_lab(&args[1]).ok_or_else(|| {
    InterpreterError::EvaluationError(format!(
      "ColorDistance: unsupported color {}",
      expr_to_string(&args[1])
    ))
  })?;

  let to_list = |t: (f64, f64, f64)| {
    Expr::List(vec![Expr::Real(t.0), Expr::Real(t.1), Expr::Real(t.2)].into())
  };

  // Decode `{name, qualifier}` distance specs (e.g. `{"CMC",
  // "Perceptibility"}`) before the per-name dispatch.
  let (dist_name, dist_qualifier): (Option<String>, Option<String>) =
    match &distance_fn {
      Some(Expr::List(items)) if items.len() == 2 => {
        let n = match &items[0] {
          Expr::String(s) => Some(s.clone()),
          _ => None,
        };
        let q = match &items[1] {
          Expr::String(s) => Some(s.clone()),
          _ => None,
        };
        (n, q)
      }
      Some(Expr::String(s)) => (Some(s.clone()), None),
      _ => (None, None),
    };

  match distance_fn {
    // Built-in named distance functions arrive as String literals.
    _ if dist_name.as_deref() == Some("CIE2000")
      || dist_name.as_deref() == Some("CIEDE2000") =>
    {
      Ok(Expr::Real(ciede2000_distance(lab1, lab2)))
    }
    _ if dist_name.as_deref() == Some("CIE76") => {
      let dl = lab1.0 - lab2.0;
      let da = lab1.1 - lab2.1;
      let db = lab1.2 - lab2.2;
      Ok(Expr::Real((dl * dl + da * da + db * db).sqrt()))
    }
    _ if dist_name.as_deref() == Some("CMC") => {
      // CMC qualifiers: "Perceptibility" → l=1, c=1 (default, used for
      // small differences); "Acceptability" → l=2, c=1.
      let (l_param, c_param) = match dist_qualifier.as_deref() {
        Some("Acceptability") => (2.0, 1.0),
        _ => (1.0, 1.0),
      };
      Ok(Expr::Real(cmc_distance(lab1, lab2, l_param, c_param)))
    }
    Some(func) => {
      // Apply the user-supplied function to the LAB triples.
      let result =
        crate::evaluator::evaluate_expr_to_expr(&Expr::CurriedCall {
          func: Box::new(func),
          args: vec![to_list(lab1), to_list(lab2)],
        })?;
      Ok(result)
    }
    None => {
      // Default: Euclidean distance in Wolfram-scaled LAB.
      let dl = lab1.0 - lab2.0;
      let da = lab1.1 - lab2.1;
      let db = lab1.2 - lab2.2;
      Ok(Expr::Real((dl * dl + da * da + db * db).sqrt()))
    }
  }
}

/// CIEDE2000 / "CIE2000" perceptual color difference between two
/// Wolfram-scaled LAB triples (L,a,b each in [0,1]). The standard
/// formula operates in the unscaled `[0,100]` LAB space; we multiply
/// by 100, run the formula, and divide the result by 100 to match
/// wolframscript's reported magnitude.
fn ciede2000_distance(lab1: (f64, f64, f64), lab2: (f64, f64, f64)) -> f64 {
  let (l1, a1, b1) = (lab1.0 * 100.0, lab1.1 * 100.0, lab1.2 * 100.0);
  let (l2, a2, b2) = (lab2.0 * 100.0, lab2.1 * 100.0, lab2.2 * 100.0);

  let c1 = (a1 * a1 + b1 * b1).sqrt();
  let c2 = (a2 * a2 + b2 * b2).sqrt();
  let avg_c = f64::midpoint(c1, c2);
  let avg_c7 = avg_c.powi(7);
  let g = 0.5 * (1.0 - (avg_c7 / (avg_c7 + 25f64.powi(7))).sqrt());

  let a1p = a1 * (1.0 + g);
  let a2p = a2 * (1.0 + g);
  let c1p = (a1p * a1p + b1 * b1).sqrt();
  let c2p = (a2p * a2p + b2 * b2).sqrt();
  let avg_cp = f64::midpoint(c1p, c2p);

  let to_deg = 180.0 / std::f64::consts::PI;
  let h1p = {
    let h = b1.atan2(a1p) * to_deg;
    if h < 0.0 { h + 360.0 } else { h }
  };
  let h2p = {
    let h = b2.atan2(a2p) * to_deg;
    if h < 0.0 { h + 360.0 } else { h }
  };

  let delta_lp = l2 - l1;
  let delta_cp = c2p - c1p;
  let cprod = c1p * c2p;
  let delta_hp_deg = if cprod == 0.0 {
    0.0
  } else {
    let d = h2p - h1p;
    if d.abs() <= 180.0 {
      d
    } else if d > 180.0 {
      d - 360.0
    } else {
      d + 360.0
    }
  };
  let delta_hp_rad = delta_hp_deg / to_deg;
  let delta_h_big = 2.0 * cprod.sqrt() * (delta_hp_rad / 2.0).sin();

  let avg_lp = f64::midpoint(l1, l2);
  let avg_hp_deg = if cprod == 0.0 {
    h1p + h2p
  } else if (h1p - h2p).abs() <= 180.0 {
    f64::midpoint(h1p, h2p)
  } else if h1p + h2p < 360.0 {
    0.5 * (h1p + h2p + 360.0)
  } else {
    0.5 * (h1p + h2p - 360.0)
  };
  let avg_hp_rad = avg_hp_deg / to_deg;
  let cos = |deg: f64| (deg / to_deg).cos();
  let t = 1.0 - 0.17 * cos(avg_hp_deg - 30.0)
    + 0.24 * cos(2.0 * avg_hp_deg)
    + 0.32 * cos(3.0 * avg_hp_deg + 6.0)
    - 0.20 * cos(4.0 * avg_hp_deg - 63.0);

  let delta_theta = 30.0 * (-((avg_hp_deg - 275.0) / 25.0).powi(2)).exp();
  let avg_cp7 = avg_cp.powi(7);
  let r_c = 2.0 * (avg_cp7 / (avg_cp7 + 25f64.powi(7))).sqrt();
  let dl_diff = avg_lp - 50.0;
  let s_l = 1.0 + 0.015 * dl_diff * dl_diff / (20.0 + dl_diff * dl_diff).sqrt();
  let s_c = 1.0 + 0.045 * avg_cp;
  let s_h = 1.0 + 0.015 * avg_cp * t;
  let r_t = -(2.0 * delta_theta / to_deg).sin() * r_c;

  let term_l = delta_lp / s_l;
  let term_c = delta_cp / s_c;
  let term_h = delta_h_big / s_h;
  let _ = avg_hp_rad; // unused but documents the radian conversion above
  let de2 =
    term_l * term_l + term_c * term_c + term_h * term_h + r_t * term_c * term_h;
  de2.sqrt() / 100.0
}

/// CMC l:c color difference. `l` and `c` weight lightness and chroma.
/// "Perceptibility" → l=2, c=1; "Acceptability" → l=1, c=1.
/// Operates on Wolfram-scaled LAB (each component in [0, 1]); returns
/// the result divided by 100 to match wolframscript's magnitude.
fn cmc_distance(
  lab1: (f64, f64, f64),
  lab2: (f64, f64, f64),
  l_param: f64,
  c_param: f64,
) -> f64 {
  let (l1, a1, b1) = (lab1.0 * 100.0, lab1.1 * 100.0, lab1.2 * 100.0);
  let (l2, a2, b2) = (lab2.0 * 100.0, lab2.1 * 100.0, lab2.2 * 100.0);

  let c1 = (a1 * a1 + b1 * b1).sqrt();
  let c2 = (a2 * a2 + b2 * b2).sqrt();

  let to_deg = 180.0 / std::f64::consts::PI;
  // h1 in degrees, in [0, 360).
  let h1 = {
    let h = b1.atan2(a1) * to_deg;
    if h < 0.0 { h + 360.0 } else { h }
  };
  // The CMC formula uses h1 (the reference color's hue).
  let cos = |deg: f64| (deg / to_deg).cos();
  let t = if (164.0..345.0).contains(&h1) {
    0.56 + (0.2 * cos(h1 + 168.0)).abs()
  } else {
    0.36 + (0.4 * cos(h1 + 35.0)).abs()
  };
  let c1_4 = c1.powi(4);
  let f = (c1_4 / (c1_4 + 1900.0)).sqrt();
  let s_l = if l1 >= 16.0 {
    0.040975 * l1 / (1.0 + 0.01765 * l1)
  } else {
    0.511
  };
  let s_c = 0.0638 * c1 / (1.0 + 0.0131 * c1) + 0.638;
  let s_h = s_c * (f * t + 1.0 - f);

  let delta_l = l1 - l2;
  let delta_c = c1 - c2;
  let delta_a = a1 - a2;
  let delta_b = b1 - b2;
  let delta_h2 = delta_a * delta_a + delta_b * delta_b - delta_c * delta_c;
  let delta_h2 = delta_h2.max(0.0);

  let term_l = delta_l / (l_param * s_l);
  let term_c = delta_c / (c_param * s_c);
  let de2 = term_l * term_l + term_c * term_c + delta_h2 / (s_h * s_h);
  de2.sqrt() / 100.0
}

/// CrossingDetect[array | image] / CrossingDetect[..., delta] — marks the
/// zero crossings: after treating values with |v| < delta as zero, an
/// element is 1 exactly when its value is positive and some 8-neighbor is
/// negative (wolframscript-verified, including that zeros neither mark
/// nor trigger). Arrays give a binary SparseArray; a single-channel image
/// gives a binary ("Bit") image.
pub fn crossing_detect_ast(
  all_args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let unevaluated = || Ok(unevaluated("CrossingDetect", all_args));
  // CornerNeighbors -> False uses only the 4 edge neighbors. None marks
  // the cells between the elements instead: each (2 × 2 block, or pair in
  // one dimension) holding both a positive and a negative value, so the
  // result is one smaller along every axis.
  let mut corners = true;
  let mut cells = false;
  let mut n_args = all_args.len();
  while n_args > 1
    && let Some((Expr::Identifier(opt), value, _)) =
      crate::functions::expr_form::rule_parts(&all_args[n_args - 1])
  {
    if opt != "CornerNeighbors" {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        &format!("CrossingDetect::optx: Unknown option {opt} in "),
        &crate::helpers::unevaluated("CrossingDetect", all_args),
        ".",
      ));
      return unevaluated();
    }
    match value {
      Expr::Identifier(v) if v == "True" || v == "Automatic" => corners = true,
      Expr::Identifier(v) if v == "False" => corners = false,
      Expr::Identifier(v) if v == "None" => cells = true,
      _ => return unevaluated(),
    }
    n_args -= 1;
  }
  let args = &all_args[..n_args];
  if args.is_empty() || args.len() > 2 {
    return unevaluated();
  }
  let delta = match args.get(1) {
    None => 0.0,
    Some(d) => match crate::functions::math_ast::try_eval_to_f64(d) {
      Some(v) if v >= 0.0 => v,
      _ => return unevaluated(),
    },
  };
  let zeroed = |v: f64| if v.abs() < delta { 0.0 } else { v };
  let cell_crossings = |grid: &Vec<Vec<f64>>| -> Vec<Vec<i128>> {
    let h = grid.len();
    let w = grid.first().map_or(0, std::vec::Vec::len);
    // A single row's cells are its adjacent pairs.
    let (rows, row_span) = if h == 1 { (1, 0) } else { (h - 1, 1) };
    let cols = w.saturating_sub(1);
    let mut out = vec![vec![0i128; cols]; rows];
    for r in 0..rows {
      for c in 0..cols {
        let (mut pos, mut neg) = (false, false);
        for rr in r..=r + row_span {
          for cc in c..=c + 1 {
            let v = zeroed(grid[rr][cc]);
            pos |= v > 0.0;
            neg |= v < 0.0;
          }
        }
        out[r][c] = i128::from(pos && neg);
      }
    }
    out
  };
  let crossings = |grid: &Vec<Vec<f64>>| -> Vec<Vec<i128>> {
    if cells {
      return cell_crossings(grid);
    }
    let h = grid.len();
    let w = grid.first().map_or(0, std::vec::Vec::len);
    let mut out = vec![vec![0i128; w]; h];
    for r in 0..h {
      for c in 0..w {
        let v = zeroed(grid[r][c]);
        if v <= 0.0 {
          continue;
        }
        'search: for dr in -1i64..=1 {
          for dc in -1i64..=1 {
            if (dr == 0 && dc == 0) || (!corners && dr != 0 && dc != 0) {
              continue;
            }
            let (nr, nc) = (r as i64 + dr, c as i64 + dc);
            if nr < 0 || nc < 0 || nr >= h as i64 || nc >= w as i64 {
              continue;
            }
            if zeroed(grid[nr as usize][nc as usize]) < 0.0 {
              out[r][c] = 1;
              break 'search;
            }
          }
        }
      }
    }
    out
  };
  let num = |e: &Expr| crate::functions::math_ast::try_eval_to_f64(e);

  match &args[0] {
    // Single-channel image → binary image.
    Expr::Image {
      width,
      height,
      channels: 1,
      data,
      ..
    } => {
      let (w, h) = (*width as usize, *height as usize);
      let grid: Vec<Vec<f64>> =
        (0..h).map(|r| data[r * w..(r + 1) * w].to_vec()).collect();
      let marked = crossings(&grid);
      let out: Vec<f64> = marked
        .iter()
        .flat_map(|row| row.iter().map(|&b| b as f64))
        .collect();
      let out_h = marked.len() as u32;
      let out_w = marked.first().map_or(0, std::vec::Vec::len) as u32;
      Ok(Expr::Image {
        color_space: None,
        display_size: None,
        width: out_w,
        height: out_h,
        channels: 1,
        data: std::sync::Arc::new(out),
        image_type: ImageType::Bit,
      })
    }
    // 1-D numeric list → binary SparseArray vector.
    Expr::List(items)
      if !items.is_empty() && items.iter().all(|e| num(e).is_some()) =>
    {
      let row: Vec<f64> = items.iter().map(|e| num(e).unwrap()).collect();
      let marked = crossings(&vec![row]);
      let dense = Expr::List(
        marked[0]
          .iter()
          .map(|&b| Expr::Integer(b))
          .collect::<Vec<_>>()
          .into(),
      );
      crate::evaluator::evaluate_expr_to_expr(&call1("SparseArray", dense))
    }
    // 2-D numeric matrix → binary SparseArray matrix. (In one dimension
    // the 8-neighborhood reduces to the two adjacent elements.)
    Expr::List(rows)
      if !rows.is_empty()
        && rows.iter().all(|r| matches!(r, Expr::List(_))) =>
    {
      let mut grid: Vec<Vec<f64>> = Vec::with_capacity(rows.len());
      let mut width: Option<usize> = None;
      for r in rows {
        let Expr::List(cells) = r else {
          return unevaluated();
        };
        if *width.get_or_insert(cells.len()) != cells.len() || cells.is_empty()
        {
          return unevaluated();
        }
        let mut vals = Vec::with_capacity(cells.len());
        for c in cells {
          match num(c) {
            Some(v) => vals.push(v),
            None => return unevaluated(),
          }
        }
        grid.push(vals);
      }
      let marked = crossings(&grid);
      let dense = Expr::List(
        marked
          .iter()
          .map(|row| {
            Expr::List(
              row
                .iter()
                .map(|&b| Expr::Integer(b))
                .collect::<Vec<_>>()
                .into(),
            )
          })
          .collect::<Vec<_>>()
          .into(),
      );
      crate::evaluator::evaluate_expr_to_expr(&call1("SparseArray", dense))
    }
    _ => unevaluated(),
  }
}

// ---------------------------------------------------------------------------
// ImageMeasurements
// ---------------------------------------------------------------------------

/// The measurements `ImageMeasurements` names, in the order it lists them.
const IMAGE_MEASUREMENT_PROPERTIES: [&str; 32] = [
  "AspectRatio",
  "Channels",
  "ColorSpace",
  "ContourHierarchy",
  "Contours",
  "DataRange",
  "DataType",
  "Dimensions",
  "Energy",
  "Entropy",
  "ImageDimensions",
  "IntensityCentroid",
  "IntensityMomentsMatrix",
  "Interleaving",
  "Max",
  "MaxIntensity",
  "Mean",
  "MeanIntensity",
  "Median",
  "MedianIntensity",
  "Min",
  "MinIntensity",
  "MinMax",
  "MinMaxIntensity",
  "PerimeterPositions",
  "SampleDepth",
  "Skew",
  "StandardDeviation",
  "StandardDeviationIntensity",
  "Total",
  "TotalIntensity",
  "Transparency",
];

/// The samples of one channel, in row order.
fn channel_samples(data: &[f64], channels: usize, channel: usize) -> Vec<f64> {
  data
    .iter()
    .skip(channel)
    .step_by(channels)
    .copied()
    .collect()
}

/// The median of a run of samples.
fn samples_median(samples: &[f64]) -> f64 {
  let mut sorted = samples.to_vec();
  sorted.sort_by(f64::total_cmp);
  let n = sorted.len();
  if n % 2 == 1 {
    sorted[n / 2]
  } else {
    f64::midpoint(sorted[n / 2 - 1], sorted[n / 2])
  }
}

/// The sample standard deviation of a run of samples.
fn samples_standard_deviation(samples: &[f64]) -> f64 {
  let n = samples.len();
  if n < 2 {
    return 0.0;
  }
  let mean = samples.iter().sum::<f64>() / n as f64;
  let sum: f64 = samples.iter().map(|v| (v - mean).powi(2)).sum();
  (sum / (n - 1) as f64).sqrt()
}

/// One measurement over each channel in turn, as a bare value for a
/// single-channel image and a list for any other.
fn per_channel(
  data: &[f64],
  channels: usize,
  measure: impl Fn(&[f64]) -> Expr,
) -> Expr {
  if channels == 1 {
    return measure(data);
  }
  Expr::List(
    (0..channels)
      .map(|c| measure(&channel_samples(data, channels, c)))
      .collect(),
  )
}

/// A single named measurement, or `None` when it is not one this handles.
fn image_measurement(
  width: u32,
  height: u32,
  channels: u8,
  data: &[f64],
  image_type: ImageType,
  color_space: Option<&'static str>,
  property: &str,
) -> Option<Expr> {
  let (w, h, ch) = (width as usize, height as usize, channels as usize);
  let real = |v: f64| Expr::Real(v);
  let count = data.len().max(1) as f64;
  // The histogram the information measures are taken over counts distinct
  // PIXELS, not distinct samples — a color pixel is one observation however
  // many channels it carries.
  let pixels = (data.len() / ch.max(1)).max(1) as f64;
  let _ = count;
  let histogram = || -> Vec<f64> {
    let mut sorted: Vec<Vec<u64>> = data
      .chunks(ch.max(1))
      .map(|p| p.iter().map(|v| v.to_bits()).collect())
      .collect();
    sorted.sort();
    let mut counts = Vec::new();
    let mut run = 0.0;
    for i in 0..sorted.len() {
      run += 1.0;
      if i + 1 == sorted.len() || sorted[i + 1] != sorted[i] {
        counts.push(run / pixels);
        run = 0.0;
      }
    }
    counts
  };
  match property {
    "Mean" => Some(per_channel(data, ch, |s| {
      real(s.iter().sum::<f64>() / s.len().max(1) as f64)
    })),
    "Total" => Some(per_channel(data, ch, |s| real(s.iter().sum()))),
    "Min" => Some(per_channel(data, ch, |s| {
      real(s.iter().copied().fold(f64::INFINITY, f64::min))
    })),
    "Max" => Some(per_channel(data, ch, |s| {
      real(s.iter().copied().fold(f64::NEG_INFINITY, f64::max))
    })),
    "Median" => Some(per_channel(data, ch, |s| real(samples_median(s)))),
    // A single sample has no sample deviation. wolframscript reports that as
    // a one-element list for the plain measure and bare for the intensity
    // one, which is its own inconsistency rather than a rule.
    "StandardDeviation" if data.len() / ch.max(1) < 2 => {
      Some(Expr::List(vec![id_expr("Indeterminate"); ch].into()))
    }
    "StandardDeviation" => Some(per_channel(data, ch, |s| {
      real(samples_standard_deviation(s))
    })),
    "MinMax" => Some(per_channel(data, ch, |s| {
      Expr::List(
        vec![
          real(s.iter().copied().fold(f64::INFINITY, f64::min)),
          real(s.iter().copied().fold(f64::NEG_INFINITY, f64::max)),
        ]
        .into(),
      )
    })),
    // The intensity measures read the gray level, which for a single-channel
    // image is the sample itself. A color image would need its luma, which
    // is not handled here.
    "MeanIntensity"
    | "TotalIntensity"
    | "MinIntensity"
    | "MaxIntensity"
    | "MedianIntensity"
    | "StandardDeviationIntensity"
    | "MinMaxIntensity"
      if ch == 1 =>
    {
      let plain = image_measurement(
        width,
        height,
        channels,
        data,
        image_type,
        color_space,
        property.trim_end_matches("Intensity"),
      )?;
      // `MinMax` is a pair either way; a lone `Indeterminate` is not wrapped
      // here the way the plain measure wraps it.
      Some(match (&plain, property) {
        (Expr::List(items), "StandardDeviationIntensity")
          if items.len() == 1 =>
        {
          items[0].clone()
        }
        _ => plain,
      })
    }
    // Shannon entropy of the sample histogram, in nats.
    "Entropy" => Some(real(
      -histogram()
        .iter()
        .map(|p| if *p > 0.0 { p * p.ln() } else { 0.0 })
        .sum::<f64>(),
    )),
    // The histogram's own squared weight.
    "Energy" => Some(real(histogram().iter().map(|p| p * p).sum())),
    // The center of mass of the intensities, over pixel centers measured from
    // the bottom left.
    "IntensityCentroid" if ch == 1 => {
      let total: f64 = data.iter().sum();
      if total == 0.0 {
        return None;
      }
      let mut cx = 0.0;
      let mut cy = 0.0;
      for (i, value) in data.iter().enumerate() {
        let (col, row) = (i % w, i / w);
        cx += (col as f64 + 0.5) * value;
        // Rows are stored from the top, and the axis runs from the bottom.
        cy += (h as f64 - row as f64 - 0.5) * value;
      }
      Some(Expr::List(vec![real(cx / total), real(cy / total)].into()))
    }
    "Channels" => Some(Expr::Integer(ch as i128)),
    "ColorSpace" => Some(match color_space {
      Some(name) => str_expr(name),
      None => id_expr("Automatic"),
    }),
    "ImageDimensions" => Some(Expr::List(
      vec![Expr::Integer(w as i128), Expr::Integer(h as i128)].into(),
    )),
    "Dimensions" => Some(Expr::List(
      if ch == 1 {
        vec![Expr::Integer(h as i128), Expr::Integer(w as i128)]
      } else {
        vec![
          Expr::Integer(h as i128),
          Expr::Integer(w as i128),
          Expr::Integer(ch as i128),
        ]
      }
      .into(),
    )),
    "AspectRatio" => crate::evaluator::evaluate_expr_to_expr(&div(
      Expr::Integer(h as i128),
      Expr::Integer(w as i128),
    ))
    .ok(),
    "DataType" => Some(Expr::String(
      match image_type {
        ImageType::Bit => "Bit",
        ImageType::Byte => "UnsignedInteger8",
        ImageType::Bit16 => "UnsignedInteger16",
        ImageType::Real32 => "Real32",
        ImageType::Real64 => "Real64",
      }
      .to_string(),
    )),
    "DataRange" => Some(Expr::List(vec![real(0.0), real(1.0)].into())),
    "Interleaving" => Some(Expr::Identifier(
      if ch == 1 { "None" } else { "True" }.to_string(),
    )),
    "SampleDepth" => Some(Expr::Integer(match image_type {
      ImageType::Bit => 1,
      ImageType::Byte => 8,
      ImageType::Bit16 => 16,
      ImageType::Real32 => 32,
      ImageType::Real64 => 64,
    })),
    "Transparency" => Some(bool_expr(false)),
    _ => None,
  }
}

/// `ImageMeasurements[image, property]` — a named measurement of an image, or
/// a list of them for a list of names.
pub fn image_measurements_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let echo = || Ok(unevaluated("ImageMeasurements", args));
  if args.len() < 2 || args.len() > 3 {
    let n = args.len();
    let noun = if n == 1 { "argument" } else { "arguments" };
    crate::emit_message(&format!(
      "ImageMeasurements::argtu: ImageMeasurements called with {n} {noun}; \
       2 or 3 arguments are expected."
    ));
    return echo();
  }
  let Expr::Image {
    width,
    height,
    channels,
    data,
    image_type,
    color_space,
    display_size: _,
  } = &args[0]
  else {
    return echo();
  };
  let one = |property: &Expr| -> Option<Result<Expr, InterpreterError>> {
    let Expr::String(name) = property else {
      return None;
    };
    if name == "Properties" {
      return Some(Ok(Expr::List(
        IMAGE_MEASUREMENT_PROPERTIES
          .iter()
          .map(|p| str_expr(p))
          .collect(),
      )));
    }
    if !IMAGE_MEASUREMENT_PROPERTIES.contains(&name.as_str()) {
      crate::emit_message(&format!(
        "ImageMeasurements::invprop: {name} is not a known image-measurement \
         property."
      ));
      return Some(echo());
    }
    image_measurement(
      *width,
      *height,
      *channels,
      data,
      *image_type,
      *color_space,
      name,
    )
    .map(Ok)
  };
  match &args[1] {
    Expr::List(names) => {
      let mut out = Vec::with_capacity(names.len());
      for name in names {
        match one(name) {
          Some(Ok(value)) => out.push(value),
          Some(Err(e)) => return Err(e),
          None => return echo(),
        }
      }
      Ok(Expr::List(out.into()))
    }
    property => match one(property) {
      Some(result) => result,
      None => echo(),
    },
  }
}

/// `{{a, b}, {c, d}}` of numbers → `[a, b, c, d]`.
fn range_pair_of_pairs(e: &Expr) -> Option<[f64; 4]> {
  let Expr::List(rows) = e else { return None };
  if rows.len() != 2 {
    return None;
  }
  let mut out = [0.0; 4];
  for (i, row) in rows.iter().enumerate() {
    let Expr::List(p) = row else { return None };
    if p.len() != 2 {
      return None;
    }
    out[2 * i] = crate::functions::math_ast::try_eval_to_f64(&p[0])?;
    out[2 * i + 1] = crate::functions::math_ast::try_eval_to_f64(&p[1])?;
  }
  Some(out)
}

/// A positive pixel count given as an integer or a real (rounded).
fn pixel_extent(e: &Expr) -> Option<usize> {
  let v = crate::functions::math_ast::try_eval_to_f64(e)?.round();
  (v >= 1.0 && v.is_finite()).then_some(v as usize)
}

/// ImageForwardTransformation[img, f, {w, h}] — map every point of `img`
/// through `f` and resample the result onto a `w × h` image.
///
/// `f` takes a `{x, y}` point (in `DataRange` coordinates, y pointing up)
/// and returns its new position. `DataRange` defaults to the pixel extent
/// of `img`; `PlotRange` (the part of the transformed plane that is shown)
/// defaults to the bounding box of the transformed image. The source is cut
/// into a lattice of cells whose corners are mapped through `f`; each cell
/// is rasterized as two triangles with the source position interpolated
/// across them, so a smooth `f` leaves no holes. `Background` fills the
/// uncovered pixels (black by default).
pub fn image_forward_transformation_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let echo = || Ok(unevaluated("ImageForwardTransformation", args));
  if args.len() < 2 {
    return echo();
  }
  let Expr::Image {
    width,
    height,
    channels,
    data,
    image_type,
    ..
  } = &args[0]
  else {
    return echo();
  };
  let (sw, sh, ch) = (*width as usize, *height as usize, *channels as usize);

  // Positional size, then options.
  let mut rest = &args[2..];
  let mut size: Option<(usize, usize)> = None;
  if let Some(first) = rest.first()
    && !matches!(first, Expr::Rule { .. } | Expr::RuleDelayed { .. })
  {
    size = match first {
      Expr::List(v) if v.len() == 2 => {
        match (pixel_extent(&v[0]), pixel_extent(&v[1])) {
          (Some(w), Some(h)) => Some((w, h)),
          _ => return echo(),
        }
      }
      // A lone width: the height follows the plot range's aspect ratio,
      // settled once that range is known.
      other => match pixel_extent(other) {
        Some(w) => Some((w, 0)),
        _ => return echo(),
      },
    };
    rest = &rest[1..];
  }
  let full_range = [0.0, sw as f64, 0.0, sh as f64];
  let data_range = option_value(rest, "DataRange")
    .and_then(range_pair_of_pairs)
    .unwrap_or(full_range);
  let plot_range =
    option_value(rest, "PlotRange").and_then(range_pair_of_pairs);
  let background: Vec<f64> =
    match option_value(rest, "Background").and_then(color_directive_to_rgb) {
      Some((r, g, b, a)) => match ch {
        1 => vec![(r + g + b) / 3.0],
        2 => vec![(r + g + b) / 3.0, a.unwrap_or(1.0)],
        3 => vec![r, g, b],
        _ => vec![r, g, b, a.unwrap_or(1.0)],
      },
      None => vec![0.0; ch],
    };

  // Lattice nodes: source pixel coordinates (u, v) → transformed (X, Y).
  let mut nx = sw.clamp(2, 400);
  let mut ny = sh.clamp(2, 400);
  if let Some((w, h)) = size {
    nx = nx.max(w.min(400));
    ny = ny.max(h.min(400));
  }
  type Node = (f64, f64, f64, f64);
  let mut nodes: Vec<Option<Node>> = Vec::with_capacity((nx + 1) * (ny + 1));
  for j in 0..=ny {
    let v = sh as f64 * j as f64 / ny as f64;
    for i in 0..=nx {
      let u = sw as f64 * i as f64 / nx as f64;
      let dx = data_range[0] + (data_range[1] - data_range[0]) * u / sw as f64;
      let dy = data_range[2]
        + (data_range[3] - data_range[2]) * (sh as f64 - v) / sh as f64;
      let point = Expr::List(vec![Expr::Real(dx), Expr::Real(dy)].into());
      let mapped = crate::evaluator::apply_function_to_arg(&args[1], &point)
        .ok()
        .and_then(|r| match &r {
          Expr::List(p) if p.len() == 2 => Some((
            crate::functions::math_ast::try_eval_to_f64(&p[0])?,
            crate::functions::math_ast::try_eval_to_f64(&p[1])?,
          )),
          _ => None,
        })
        .filter(|(x, y)| x.is_finite() && y.is_finite());
      nodes.push(mapped.map(|(x, y)| (x, y, u, v)));
    }
  }

  let range = plot_range.unwrap_or_else(|| {
    let (mut x0, mut x1) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut y0, mut y1) = (f64::INFINITY, f64::NEG_INFINITY);
    for (x, y, _, _) in nodes.iter().flatten() {
      x0 = x0.min(*x);
      x1 = x1.max(*x);
      y0 = y0.min(*y);
      y1 = y1.max(*y);
    }
    [x0, x1, y0, y1]
  });
  let (rw, rh) = (range[1] - range[0], range[3] - range[2]);
  if !(rw.is_finite() && rh.is_finite()) || rw <= 0.0 || rh <= 0.0 {
    return echo();
  }
  let (ow, oh) = match size {
    Some((w, 0)) => (w, ((w as f64 * rh / rw).round() as usize).max(1)),
    Some(s) => s,
    None => (sw, sh),
  };
  if ow.saturating_mul(oh) > 64_000_000 {
    return echo();
  }

  let mut out = Vec::with_capacity(ow * oh * ch);
  for _ in 0..ow * oh {
    out.extend_from_slice(&background);
  }

  // Source sample at continuous pixel position (u, v) (pixel centers at +½).
  let sample = |u: f64, v: f64, dst: &mut [f64]| {
    let fx = (u - 0.5).clamp(0.0, sw as f64 - 1.0);
    let fy = (v - 0.5).clamp(0.0, sh as f64 - 1.0);
    let (x0, y0) = (fx.floor() as usize, fy.floor() as usize);
    let (x1, y1) = ((x0 + 1).min(sw - 1), (y0 + 1).min(sh - 1));
    let (tx, ty) = (fx - x0 as f64, fy - y0 as f64);
    for (c, d) in dst.iter_mut().enumerate() {
      let at = |x: usize, y: usize| data[(y * sw + x) * ch + c];
      *d = (at(x0, y0) * (1.0 - tx) + at(x1, y0) * tx) * (1.0 - ty)
        + (at(x0, y1) * (1.0 - tx) + at(x1, y1) * tx) * ty;
    }
  };

  // Output pixel coordinates of a node (continuous, y pointing down).
  let to_px = |x: f64, y: f64| {
    (
      (x - range[0]) / rw * ow as f64,
      (range[3] - y) / rh * oh as f64,
    )
  };
  let mut raster = |tri: [Node; 3]| {
    let p: Vec<(f64, f64)> = tri.iter().map(|n| to_px(n.0, n.1)).collect();
    let min_x = p.iter().map(|q| q.0).fold(f64::INFINITY, f64::min);
    let max_x = p.iter().map(|q| q.0).fold(f64::NEG_INFINITY, f64::max);
    let min_y = p.iter().map(|q| q.1).fold(f64::INFINITY, f64::min);
    let max_y = p.iter().map(|q| q.1).fold(f64::NEG_INFINITY, f64::max);
    if max_x < 0.0 || max_y < 0.0 || min_x > ow as f64 || min_y > oh as f64 {
      return;
    }
    let det = (p[1].1 - p[2].1) * (p[0].0 - p[2].0)
      + (p[2].0 - p[1].0) * (p[0].1 - p[2].1);
    if det.abs() < 1e-12 {
      return;
    }
    let ix0 = (min_x - 0.5).ceil().max(0.0) as usize;
    let ix1 = (max_x - 0.5).floor().min(ow as f64 - 1.0);
    let iy0 = (min_y - 0.5).ceil().max(0.0) as usize;
    let iy1 = (max_y - 0.5).floor().min(oh as f64 - 1.0);
    if ix1 < 0.0 || iy1 < 0.0 {
      return;
    }
    let eps = -1e-9;
    for iy in iy0..=(iy1 as usize) {
      for ix in ix0..=(ix1 as usize) {
        let (qx, qy) = (ix as f64 + 0.5, iy as f64 + 0.5);
        let l0 = ((p[1].1 - p[2].1) * (qx - p[2].0)
          + (p[2].0 - p[1].0) * (qy - p[2].1))
          / det;
        let l1 = ((p[2].1 - p[0].1) * (qx - p[2].0)
          + (p[0].0 - p[2].0) * (qy - p[2].1))
          / det;
        let l2 = 1.0 - l0 - l1;
        if l0 < eps || l1 < eps || l2 < eps {
          continue;
        }
        let u = l0 * tri[0].2 + l1 * tri[1].2 + l2 * tri[2].2;
        let v = l0 * tri[0].3 + l1 * tri[1].3 + l2 * tri[2].3;
        let base = (iy * ow + ix) * ch;
        sample(u, v, &mut out[base..base + ch]);
      }
    }
  };
  for j in 0..ny {
    for i in 0..nx {
      let at = |di: usize, dj: usize| nodes[(j + dj) * (nx + 1) + i + di];
      if let (Some(a), Some(b), Some(c), Some(d)) =
        (at(0, 0), at(1, 0), at(0, 1), at(1, 1))
      {
        raster([a, b, c]);
        raster([b, d, c]);
      }
    }
  }

  Ok(Expr::Image {
    color_space: None,
    display_size: None,
    width: ow as u32,
    height: oh as u32,
    channels: *channels,
    data: Arc::new(out),
    image_type: *image_type,
  })
}

/// ImagePerspectiveTransformation[img, tf] / ImagePerspectiveTransformation[
/// img, m] — move the image's content by the projective map `tf` (a
/// `TransformationFunction`, or the matrix `m`: 2×2 linear or 3×3
/// homogeneous). Each output pixel samples the input at the inverse
/// map, so this is `ImageTransformation[img, InverseFunction[tf]]`, with
/// the same size, coordinate system and options.
pub fn image_perspective_transformation_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let echo = || Ok(unevaluated("ImagePerspectiveTransformation", args));
  if args.len() < 2 || !matches!(&args[0], Expr::Image { .. }) {
    if let Some(first) = args.first()
      && !matches!(first, Expr::Image { .. })
    {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "ImagePerspectiveTransformation::imginv: Expecting an image or graphics instead of ",
        first,
        ".",
      ));
    }
    return echo();
  }
  let matrix = match &args[1] {
    Expr::FunctionCall { name, args: tf }
      if name == "TransformationFunction" && tf.len() == 1 =>
    {
      &tf[0]
    }
    m @ Expr::List(_) => m,
    _ => return echo(),
  };
  let Some((rows, cols, m)) = parse_numeric_matrix(matrix) else {
    return echo();
  };
  // Homogeneous 3×3 form of the map.
  let h: [[f64; 3]; 3] = match (rows, cols) {
    (2, 2) => [[m[0], m[1], 0.0], [m[2], m[3], 0.0], [0.0, 0.0, 1.0]],
    (3, 3) => [[m[0], m[1], m[2]], [m[3], m[4], m[5]], [m[6], m[7], m[8]]],
    _ => return echo(),
  };
  let det = h[0][0] * (h[1][1] * h[2][2] - h[1][2] * h[2][1])
    - h[0][1] * (h[1][0] * h[2][2] - h[1][2] * h[2][0])
    + h[0][2] * (h[1][0] * h[2][1] - h[1][1] * h[2][0]);
  if det == 0.0 || !det.is_finite() {
    return echo();
  }
  let cof = |r: usize, c: usize| {
    let (r0, r1) = ((r + 1) % 3, (r + 2) % 3);
    let (c0, c1) = ((c + 1) % 3, (c + 2) % 3);
    h[r0][c0] * h[r1][c1] - h[r0][c1] * h[r1][c0]
  };
  // inverse[i][j] = cofactor[j][i] / det
  let inverse = Expr::List(
    (0..3)
      .map(|i| {
        Expr::List((0..3).map(|j| Expr::Real(cof(j, i) / det)).collect())
      })
      .collect(),
  );
  let mut rest = vec![
    args[0].clone(),
    call("TransformationFunction", vec![inverse]),
  ];
  rest.extend(args[2..].iter().cloned());
  image_transformation_ast(&rest)
}

/// ImageTransformation[img, f] — build an image whose every pixel takes the
/// color `img` has at the point `f` maps that pixel's position to.
///
/// `f` receives an `{x, y}` point of the output (in `PlotRange` coordinates,
/// y pointing up) and returns a point of the input (in `DataRange`
/// coordinates); both ranges default to the pixel extent of `img`. The
/// result is `img`-sized unless a size is given. Positions that land
/// outside the input take the `Padding` value (black by default;
/// `"Fixed"` repeats the nearest edge pixel).
pub fn image_transformation_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let echo = || Ok(unevaluated("ImageTransformation", args));
  if args.len() < 2 {
    return echo();
  }
  let Expr::Image {
    width,
    height,
    channels,
    data,
    image_type,
    ..
  } = &args[0]
  else {
    // A graphic would be rasterized first; anything else is no image.
    let graphic = matches!(&args[0], Expr::Graphics { .. })
      || matches!(&args[0], Expr::FunctionCall { name, .. }
        if matches!(name.as_str(), "Graphics" | "Graphics3D" | "Video"));
    if !graphic {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "ImageTransformation::imgvinv: Expecting an image, graphics or \
         video instead of ",
        &args[0],
        ".",
      ));
    }
    return echo();
  };
  let (sw, sh, ch) = (*width as usize, *height as usize, *channels as usize);

  let mut rest = &args[2..];
  let mut size = (sw, sh);
  if let Some(first) = rest.first()
    && !matches!(first, Expr::Rule { .. } | Expr::RuleDelayed { .. })
  {
    size = match first {
      Expr::List(v) if v.len() == 2 => {
        match (pixel_extent(&v[0]), pixel_extent(&v[1])) {
          (Some(w), Some(h)) => (w, h),
          _ => return echo(),
        }
      }
      other => match pixel_extent(other) {
        Some(w) => (
          w,
          ((w as f64 * sh as f64 / sw as f64).round() as usize).max(1),
        ),
        _ => return echo(),
      },
    };
    rest = &rest[1..];
  }
  let (ow, oh) = size;
  if ow.saturating_mul(oh) > 4_000_000 {
    return echo();
  }
  // `DataRange -> Automatic` puts the image on {{0, 1}, {0, h/w}};
  // `Full` uses pixel coordinates.
  let data_range = match option_value(rest, "DataRange") {
    Some(Expr::Identifier(s)) if s == "Full" => {
      [0.0, sw as f64, 0.0, sh as f64]
    }
    other => other.and_then(range_pair_of_pairs).unwrap_or([
      0.0,
      1.0,
      0.0,
      sh as f64 / sw as f64,
    ]),
  };
  let plot_range = match option_value(rest, "PlotRange") {
    Some(Expr::Identifier(s)) if s == "Full" => {
      [0.0, sw as f64, 0.0, sh as f64]
    }
    other => other.and_then(range_pair_of_pairs).unwrap_or(data_range),
  };
  // The default resampling takes the pixel a point falls in; "Linear"
  // interpolates between the four nearest pixel centers.
  let linear = matches!(
    option_value(rest, "Resampling"),
    Some(Expr::String(s)) if s == "Linear" || s == "Bilinear"
  );
  let (dw, dh) = (data_range[1] - data_range[0], data_range[3] - data_range[2]);
  let (pw, ph) = (plot_range[1] - plot_range[0], plot_range[3] - plot_range[2]);
  if dw <= 0.0 || dh <= 0.0 || pw <= 0.0 || ph <= 0.0 {
    return echo();
  }

  // `None` clamps to the nearest edge pixel; otherwise the fill value.
  let padding: Option<Vec<f64>> = match option_value(rest, "Padding") {
    Some(Expr::String(s)) if s == "Fixed" => None,
    Some(value) => {
      Some(if let Some((r, g, b, a)) = color_directive_to_rgb(value) {
        match ch {
          1 => vec![(r + g + b) / 3.0],
          2 => vec![(r + g + b) / 3.0, a.unwrap_or(1.0)],
          3 => vec![r, g, b],
          _ => vec![r, g, b, a.unwrap_or(1.0)],
        }
      } else {
        let v =
          crate::functions::math_ast::try_eval_to_f64(value).unwrap_or(0.0);
        vec![v; ch]
      })
    }
    None => Some(vec![0.0; ch]),
  };

  // The source point of output point (x, y): the mapping compiled to
  // machine arithmetic where it can be, so that each pixel costs a few
  // float operations rather than an evaluation of the function.
  let compiled = compiled_point_map(&args[1]);
  let map_point = |x: f64, y: f64| -> Option<(f64, f64)> {
    let source = match &compiled {
      Some([fx, fy]) => Some((fx.eval(&[x, y]), fy.eval(&[x, y]))),
      None => evaluate_point_map(&args[1], x, y),
    };
    source.filter(|(sx, sy)| sx.is_finite() && sy.is_finite())
  };

  let mut out = Vec::with_capacity(ow * oh * ch);
  for iy in 0..oh {
    let y = plot_range[3] - ph * (iy as f64 + 0.5) / oh as f64;
    for ix in 0..ow {
      let x = plot_range[0] + pw * (ix as f64 + 0.5) / ow as f64;
      let source = map_point(x, y);
      // Continuous source pixel position (pixel centers at +½, y down).
      let uv = source.map(|(sx, sy)| {
        (
          (sx - data_range[0]) / dw * sw as f64,
          (data_range[3] - sy) / dh * sh as f64,
        )
      });
      // The value of source pixel (x, y), or the padding outside the image
      // ("Fixed" padding repeats the nearest edge pixel).
      let pixel = |x: i64, y: i64, c: usize| -> f64 {
        let inside = (0..sw as i64).contains(&x) && (0..sh as i64).contains(&y);
        match (&padding, inside) {
          (_, true) | (None, false) => {
            let x = x.clamp(0, sw as i64 - 1) as usize;
            let y = y.clamp(0, sh as i64 - 1) as usize;
            data[(y * sw + x) * ch + c]
          }
          (Some(fill), false) => fill[c],
        }
      };
      match uv {
        Some((u, v)) if linear => {
          let (fx, fy) = (u - 0.5, v - 0.5);
          let (x0, y0) = (fx.floor() as i64, fy.floor() as i64);
          let (tx, ty) = (fx - x0 as f64, fy - y0 as f64);
          for c in 0..ch {
            out.push(
              (pixel(x0, y0, c) * (1.0 - tx) + pixel(x0 + 1, y0, c) * tx)
                * (1.0 - ty)
                + (pixel(x0, y0 + 1, c) * (1.0 - tx)
                  + pixel(x0 + 1, y0 + 1, c) * tx)
                  * ty,
            );
          }
        }
        Some((u, v)) => {
          let (x, y) = (u.floor() as i64, v.floor() as i64);
          for c in 0..ch {
            out.push(pixel(x, y, c));
          }
        }
        None => match &padding {
          Some(fill) => out.extend_from_slice(fill),
          None => out.extend(std::iter::repeat_n(0.0, ch)),
        },
      }
    }
  }

  Ok(Expr::Image {
    color_space: None,
    display_size: None,
    width: ow as u32,
    height: oh as u32,
    channels: *channels,
    data: Arc::new(out),
    image_type: *image_type,
  })
}

/// The image of the point `{x, y}` under the coordinate map `f`, evaluated
/// by the interpreter; `None` unless it is a pair of real numbers.
fn evaluate_point_map(f: &Expr, x: f64, y: f64) -> Option<(f64, f64)> {
  let point = Expr::List(vec![Expr::Real(x), Expr::Real(y)].into());
  match &crate::evaluator::apply_function_to_arg(f, &point).ok()? {
    Expr::List(p) if p.len() == 2 => Some((
      crate::functions::math_ast::try_eval_to_f64(&p[0])?,
      crate::functions::math_ast::try_eval_to_f64(&p[1])?,
    )),
    _ => None,
  }
}

/// The coordinate map `f` of `ImageTransformation` compiled to machine
/// arithmetic: `f` applied to a symbolic point `{x, y}` must give a pair of
/// numeric expressions in `x` and `y`. The compiled pair is checked against
/// the interpreter at a few points, so a map whose symbolic evaluation
/// differs from its numeric one (a definition restricted to numbers, say)
/// keeps being evaluated point by point.
fn compiled_point_map(
  f: &Expr,
) -> Option<[crate::functions::ode_ast::CompiledReal; 2]> {
  use crate::functions::ode_ast::CompiledReal;
  let vars = [
    "ImageTransformation$x".to_string(),
    "ImageTransformation$y".to_string(),
  ];
  let point = Expr::List(
    vec![
      Expr::Identifier(vars[0].clone()),
      Expr::Identifier(vars[1].clone()),
    ]
    .into(),
  );
  crate::push_quiet();
  let image = crate::evaluator::apply_function_to_arg(f, &point);
  crate::pop_quiet();
  let Ok(Expr::List(p)) = &image else {
    return None;
  };
  let [px, py] = &p[..] else {
    return None;
  };
  let compiled = [CompiledReal::new(px, &vars)?, CompiledReal::new(py, &vars)?];
  let probes = [(0.25, -0.5), (-0.75, 0.125), (1.5, 0.875)];
  for (x, y) in probes {
    let fast = (compiled[0].eval(&[x, y]), compiled[1].eval(&[x, y]));
    let close = |a: f64, b: f64| {
      (a.is_nan() && b.is_nan())
        || a == b
        || (a - b).abs() <= 1e-9 * a.abs().max(b.abs()).max(1.0)
    };
    crate::push_quiet();
    let slow = evaluate_point_map(f, x, y);
    crate::pop_quiet();
    let agrees = match slow {
      Some((sx, sy)) => close(fast.0, sx) && close(fast.1, sy),
      None => !(fast.0.is_finite() && fast.1.is_finite()),
    };
    if !agrees {
      return None;
    }
  }
  Some(compiled)
}

/// Bounding box `[xmin, xmax, ymin, ymax]` of the 2D points in a graphics
/// primitive tree (circle and disk radii included).
fn primitive_bounds(e: &Expr, bounds: &mut Option<[f64; 4]>) {
  fn grow(b: &mut Option<[f64; 4]>, x: f64, y: f64) {
    match b {
      Some(r) => {
        r[0] = r[0].min(x);
        r[1] = r[1].max(x);
        r[2] = r[2].min(y);
        r[3] = r[3].max(y);
      }
      None => *b = Some([x, x, y, y]),
    }
  }
  fn point_of(e: &Expr) -> Option<(f64, f64)> {
    match e {
      Expr::List(p) if p.len() == 2 => Some((
        crate::functions::math_ast::try_eval_to_f64(&p[0])?,
        crate::functions::math_ast::try_eval_to_f64(&p[1])?,
      )),
      _ => None,
    }
  }
  match e {
    Expr::List(items) => match point_of(e) {
      Some((x, y)) => grow(bounds, x, y),
      None => items.iter().for_each(|i| primitive_bounds(i, bounds)),
    },
    Expr::FunctionCall { name, args }
      if matches!(
        name.as_str(),
        "Disk" | "Circle" | "Rectangle" | "Line" | "Point" | "Polygon"
      ) =>
    {
      if let Some(first) = args.first() {
        let radius = if matches!(name.as_str(), "Disk" | "Circle") {
          match args.get(1) {
            Some(r) => crate::functions::math_ast::try_eval_to_f64(r),
            None => Some(1.0),
          }
          .unwrap_or(0.0)
        } else {
          0.0
        };
        if let Some((x, y)) = point_of(first) {
          grow(bounds, x - radius, y - radius);
          grow(bounds, x + radius, y + radius);
        } else if radius == 0.0 || !matches!(name.as_str(), "Disk" | "Circle") {
          primitive_bounds(first, bounds);
        } else {
          grow(bounds, -radius, -radius);
          grow(bounds, radius, radius);
        }
      }
      if matches!(name.as_str(), "Rectangle")
        && let Some(second) = args.get(1)
      {
        primitive_bounds(second, bounds);
      }
    }
    _ => {}
  }
}

/// Expand one `HighlightImage` annotation into plain graphics primitives:
/// `ImageMarker[pts, graphic]` places a copy of `graphic` (in image pixel
/// units) centered on each point; anything else is already a primitive.
fn highlight_primitives(mark: &Expr, out: &mut Vec<Expr>) {
  match mark {
    Expr::List(items) => {
      items.iter().for_each(|m| highlight_primitives(m, out));
    }
    Expr::FunctionCall { name, args } if name == "ImageMarker" => {
      let Some(points) = args.first() else { return };
      let Some(Expr::FunctionCall {
        name: gname,
        args: gargs,
      }) = args.get(1)
      else {
        return;
      };
      if gname != "Graphics" || gargs.is_empty() {
        return;
      }
      let prims = &gargs[0];
      let center = if let Some(r) =
        option_value(&gargs[1..], "PlotRange").and_then(range_pair_of_pairs)
      {
        (f64::midpoint(r[0], r[1]), f64::midpoint(r[2], r[3]))
      } else {
        let mut b = None;
        primitive_bounds(prims, &mut b);
        b.map_or((0.0, 0.0), |r| {
          (f64::midpoint(r[0], r[1]), f64::midpoint(r[2], r[3]))
        })
      };
      let pts: Vec<&Expr> = match points {
        Expr::List(p)
          if p.len() == 2
            && p.iter().all(|c| {
              crate::functions::math_ast::try_eval_to_f64(c).is_some()
            }) =>
        {
          vec![points]
        }
        Expr::List(p) => p.iter().collect(),
        _ => return,
      };
      for pt in pts {
        let Expr::List(xy) = pt else { continue };
        if xy.len() != 2 {
          continue;
        }
        let (Some(x), Some(y)) = (
          crate::functions::math_ast::try_eval_to_f64(&xy[0]),
          crate::functions::math_ast::try_eval_to_f64(&xy[1]),
        ) else {
          continue;
        };
        out.push(call(
          "Translate",
          vec![
            prims.clone(),
            Expr::List(
              vec![Expr::Real(x - center.0), Expr::Real(y - center.1)].into(),
            ),
          ],
        ));
      }
    }
    other => out.push(other.clone()),
  }
}

/// A pixel position `{x, y}` in a `HighlightImage` mark list.
fn highlight_pixel_pair(e: &Expr) -> bool {
  matches!(e, Expr::List(xy) if xy.len() == 2
    && xy.iter().all(|c| crate::functions::math_ast::try_eval_to_f64(c).is_some()))
}

fn is_color_directive(e: &Expr) -> bool {
  matches!(e, Expr::FunctionCall { name, .. } if matches!(name.as_str(),
    "RGBColor" | "GrayLevel" | "Hue" | "CMYKColor" | "LABColor" | "LCHColor"
      | "LUVColor" | "XYZColor"))
}

/// One `HighlightImage` mark as wolframscript writes it into the overlay:
/// curves get `Opacity[1]`, a color also colors the edges, `ImageMarker`
/// becomes an inset glyph. The items it produces are spliced into the
/// enclosing list. `None` for a mark that is drawn as a mask (an image).
fn highlight_mark(mark: &Expr) -> Option<Vec<Expr>> {
  let opaque =
    |e: Expr| Expr::List(vec![call1("Opacity", Expr::Integer(1)), e].into());
  Some(match mark {
    Expr::Image { .. } => return None,
    _ if is_color_directive(mark) => {
      vec![mark.clone(), call1("EdgeForm", mark.clone())]
    }
    _ if highlight_pixel_pair(mark) => {
      vec![opaque(call1("Point", mark.clone()))]
    }
    Expr::List(items) => {
      let mut out = Vec::new();
      for item in items {
        out.extend(highlight_mark(item)?);
      }
      vec![Expr::List(out.into())]
    }
    Expr::FunctionCall { name, args }
      if matches!(name.as_str(), "Point" | "Line" | "Circle" | "Arrow")
        && !args.is_empty() =>
    {
      vec![opaque(mark.clone())]
    }
    Expr::FunctionCall { name, args }
      if name == "Style" && !args.is_empty() =>
    {
      let mut inner = highlight_mark(&args[0])?;
      let body = if inner.len() == 1 {
        inner.remove(0)
      } else {
        Expr::List(inner.into())
      };
      let mut styles = Vec::new();
      for st in &args[1..] {
        if is_color_directive(st) {
          styles.push(st.clone());
          styles.push(call1("EdgeForm", st.clone()));
        } else {
          styles.push(st.clone());
        }
      }
      vec![call("Style", vec![body, Expr::List(styles.into())])]
    }
    Expr::FunctionCall { name, args }
      if name == "ImageMarker" && !args.is_empty() =>
    {
      let points = &args[0];
      match args.get(1) {
        Some(g @ Expr::FunctionCall { name: gname, .. })
          if gname == "Graphics" =>
        {
          let pts: Vec<Expr> = if highlight_pixel_pair(points) {
            vec![points.clone()]
          } else if let Expr::List(ps) = points {
            ps.to_vec()
          } else {
            return Some(vec![mark.clone()]);
          };
          let pair = |a: i128, b: i128| {
            Expr::List(vec![Expr::Integer(a), Expr::Integer(b)].into())
          };
          vec![call(
            "GeometricTransformation",
            vec![
              call(
                "Inset",
                vec![
                  g.clone(),
                  pair(0, 0),
                  id_expr("Center"),
                  id_expr("Automatic"),
                  pair(1, 0),
                ],
              ),
              Expr::List(
                pts
                  .into_iter()
                  .map(|p| Expr::List(vec![p].into()))
                  .collect::<Vec<_>>()
                  .into(),
              ),
            ],
          )]
        }
        shape => {
          let glyph = match shape {
            Some(Expr::String(s)) if s == "Circle" => image_marker_glyph(true),
            None => image_marker_glyph(false),
            _ => return Some(vec![mark.clone()]),
          };
          let at = |p: &Expr| {
            call(
              "Inset",
              vec![
                glyph.clone(),
                p.clone(),
                id_expr("Center"),
                call1("Scaled", Expr::Integer(5)),
                Expr::List(vec![Expr::Integer(1), Expr::Integer(0)].into()),
              ],
            )
          };
          if highlight_pixel_pair(points) {
            vec![at(points)]
          } else if let Expr::List(ps) = points {
            ps.iter().map(at).collect()
          } else {
            vec![mark.clone()]
          }
        }
      }
    }
    _ => vec![mark.clone()],
  })
}

/// The default `ImageMarker` glyphs: a cross hair, or a ring.
fn image_marker_glyph(ring: bool) -> Expr {
  let int_pair = |a: i128, b: i128| {
    Expr::List(vec![Expr::Integer(a), Expr::Integer(b)].into())
  };
  let offset = |d: (i128, i128), p: (i128, i128)| {
    call("Offset", vec![int_pair(d.0, d.1), int_pair(p.0, p.1)])
  };
  let line = |pts: Vec<Expr>| call1("Line", Expr::List(pts.into()));
  let black = call1("GrayLevel", Expr::Integer(0));
  let white = call1("GrayLevel", Expr::Integer(1));
  let (prims, antialias) = if ring {
    (
      vec![
        black,
        call1("Circle", offset((0, -1), (0, 0))),
        white,
        call1("Circle", int_pair(0, 0)),
      ],
      "True",
    )
  } else {
    (
      vec![
        black,
        line(vec![offset((0, -1), (-1, 0)), offset((0, -1), (1, 0))]),
        line(vec![offset((1, 0), (0, 1)), offset((1, 0), (0, -1))]),
        white,
        line(vec![int_pair(-1, 0), int_pair(1, 0)]),
        line(vec![int_pair(0, 1), int_pair(0, -1)]),
      ],
      "False",
    )
  };
  call(
    "Style",
    vec![
      call1("Graphics", Expr::List(prims.into())),
      rule_expr(id_expr("Antialiasing"), id_expr(antialias)),
    ],
  )
}

/// The options `HighlightImage` passes on to the `Graphics` it returns.
const HIGHLIGHT_IMAGE_OPTIONS: &[&str] = &[
  "AlignmentPoint",
  "AspectRatio",
  "Axes",
  "AxesLabel",
  "AxesOrigin",
  "AxesStyle",
  "Background",
  "BaselinePosition",
  "BaseStyle",
  "ColorOutput",
  "ContentSelectable",
  "CoordinatesToolOptions",
  "DataRange",
  "DisplayFunction",
  "Epilog",
  "FormatType",
  "Frame",
  "FrameLabel",
  "FrameStyle",
  "FrameTicks",
  "FrameTicksStyle",
  "GridLines",
  "GridLinesStyle",
  "ImageLabels",
  "ImageLegends",
  "ImageMargins",
  "ImagePadding",
  "ImageSize",
  "ImageSizeRaw",
  "LabelStyle",
  "Method",
  "PlotInteractivity",
  "PlotLabel",
  "PlotRange",
  "PlotRangeClipping",
  "PlotRangePadding",
  "PlotRegion",
  "PreserveImageOptions",
  "Prolog",
  "RotateLabel",
  "Ticks",
  "TicksStyle",
];

/// HighlightImage[img, marks, style, opts] — the `Graphics` wolframscript
/// builds: the image as an RGB byte inset spanning `{{0, w}, {0, h}}`, the
/// marks over it in pixel coordinates, and a magenta default style
/// (`"HighlightColor"` changes it). A string `style` gives the image an
/// alpha channel and unfilled faces; `"Darken"`/`"Lighten"`/`"Remove"`
/// also change its pixels.
pub fn highlight_image_ast(
  args: &[Expr],
  eval_fn: &dyn Fn(&Expr) -> Result<Expr, InterpreterError>,
) -> Result<Expr, InterpreterError> {
  let echo = || Ok(unevaluated("HighlightImage", args));
  let Some(Expr::Image {
    width,
    height,
    channels,
    data,
    ..
  }) = args.first()
  else {
    return echo();
  };
  let is_opt =
    |e: &Expr| matches!(e, Expr::Rule { .. } | Expr::RuleDelayed { .. });
  let positional: Vec<&Expr> =
    args[1..].iter().take_while(|a| !is_opt(a)).collect();
  let opts: Vec<&Expr> = args[1 + positional.len()..].iter().collect();
  let Some(marks) = positional.first() else {
    return echo();
  };
  let style = positional.get(1);
  let mut color = call(
    "RGBColor",
    vec![Expr::Integer(1), Expr::Integer(0), Expr::Integer(1)],
  );
  let mut user_opts = Vec::new();
  let mut own_method = false;
  for o in &opts {
    let (Expr::Rule {
      pattern,
      replacement,
    }
    | Expr::RuleDelayed {
      pattern,
      replacement,
    }) = o
    else {
      return echo();
    };
    match pattern.as_ref() {
      Expr::String(k) if k == "HighlightColor" => {
        color = (**replacement).clone();
      }
      // A `Method` replaces the default one and leaves faces unset.
      Expr::Identifier(k) if k == "Method" => own_method = true,
      Expr::Identifier(k) | Expr::String(k)
        if HIGHLIGHT_IMAGE_OPTIONS.contains(&k.as_str()) =>
      {
        user_opts.push((*o).clone());
      }
      _ => {
        crate::emit_message(&crate::syntax::format_message_pieces(&[
          crate::syntax::MessagePiece::Text(
            "HighlightImage::optx: Unknown option ".to_string(),
          ),
          crate::syntax::MessagePiece::Expr(pattern),
          crate::syntax::MessagePiece::Text(" in ".to_string()),
          crate::syntax::MessagePiece::Expr(&unevaluated(
            "HighlightImage",
            args,
          )),
          crate::syntax::MessagePiece::Text(".".to_string()),
        ]));
        return echo();
      }
    }
  }
  // Marks drawn as a mask have no symbolic overlay here; draw them into
  // the pixels instead.
  let top_items: Option<Vec<Expr>> = if highlight_pixel_pair(marks) {
    Some(vec![
      call1("Opacity", Expr::Integer(1)),
      call1("Point", (*marks).clone()),
    ])
  } else {
    match marks {
      Expr::List(items)
        if !items.is_empty() && items.iter().all(highlight_pixel_pair) =>
      {
        Some(vec![Expr::List(
          vec![
            call1("Opacity", Expr::Integer(1)),
            call1("Point", (*marks).clone()),
          ]
          .into(),
        )])
      }
      Expr::List(items)
        if items
          .iter()
          .all(|i| !matches!(i, Expr::List(_)) || highlight_pixel_pair(i)) =>
      {
        let mut out = Vec::new();
        let mut ok = true;
        for i in items {
          match highlight_mark(i) {
            Some(v) => out.extend(v),
            None => ok = false,
          }
        }
        ok.then_some(out)
      }
      _ => highlight_mark(marks),
    }
  };
  let Some(items) = top_items else {
    return highlight_image_raster(args, eval_fn);
  };

  let (w, h, ch) = (*width as usize, *height as usize, *channels as usize);
  // Any style argument gives the image an alpha channel and unfilled faces.
  let string_style = style.is_some();
  let style_name = match style {
    Some(Expr::String(s)) => s.as_str(),
    _ => "",
  };
  // Byte values round half to even, as wolframscript's conversion does.
  let even = |x: f64| -> i128 { x.round_ties_even() as i128 };
  let mut rows = Vec::with_capacity(h);
  for y in 0..h {
    let mut row = Vec::with_capacity(w);
    for x in 0..w {
      let base = (y * w + x) * ch;
      let (rgb, alpha): ([f64; 3], Option<f64>) = match ch {
        1 => ([data[base]; 3], None),
        2 => ([data[base]; 3], Some(data[base + 1])),
        3 => ([data[base], data[base + 1], data[base + 2]], None),
        _ => (
          [data[base], data[base + 1], data[base + 2]],
          Some(data[base + 3]),
        ),
      };
      let mut px: Vec<i128> = rgb
        .iter()
        .map(|v| even(v.clamp(0.0, 1.0) * 255.0))
        .collect();
      let mut a = alpha.map(|v| even(v.clamp(0.0, 1.0) * 255.0));
      if string_style {
        a = a.or(Some(255));
        match style_name {
          "Darken" => px = px.iter().map(|&v| even(v as f64 * 0.3)).collect(),
          "Lighten" => {
            px = px.iter().map(|&v| even(v as f64 * 0.3 + 178.5)).collect();
          }
          "Remove" => {
            px = vec![0, 0, 0];
            a = Some(0);
          }
          _ => {}
        }
      }
      if let Some(a) = a {
        px.push(a);
      }
      row.push(Expr::List(
        px.into_iter().map(Expr::Integer).collect::<Vec<_>>().into(),
      ));
    }
    rows.push(Expr::List(row.into()));
  }
  let inset_image = eval_fn(&call(
    "Image",
    vec![
      Expr::List(rows.into()),
      Expr::String("Byte".into()),
      rule_expr(id_expr("ColorSpace"), Expr::String("RGB".into())),
    ],
  ))?;
  let int_pair = |a: i128, b: i128| {
    Expr::List(vec![Expr::Integer(a), Expr::Integer(b)].into())
  };
  let mut content = vec![call(
    "Style",
    vec![
      call(
        "Inset",
        vec![
          inset_image,
          int_pair(0, 0),
          int_pair(0, 0),
          int_pair(w as i128, h as i128),
        ],
      ),
      rule_expr(id_expr("Selectable"), id_expr("False")),
    ],
  )];
  let color_style = own_method;
  if color_style {
    content.push(call0("FaceForm"));
  }
  content.extend(items);
  let rule = |k: &str, v: Expr| rule_expr(id_expr(k), v);
  let method = rule(
    "Method",
    Expr::List(
      vec![
        id_expr("Automatic"),
        rule_expr(Expr::String("GridLinesInFront".into()), id_expr("True")),
      ]
      .into(),
    ),
  );
  let mut options = user_opts;
  if color_style {
    options.push(method.clone());
  }
  options.push(rule(
    "PlotRange",
    Expr::List(vec![int_pair(0, w as i128), int_pair(0, h as i128)].into()),
  ));
  options.push(rule("PlotRangePadding", id_expr("None")));
  options.push(rule(
    "ImageSizeRaw",
    Expr::List(vec![Expr::Real(w as f64), Expr::Real(h as f64)].into()),
  ));
  if !color_style {
    options.push(method);
  }
  let face_opacity = if string_style {
    Expr::Integer(0)
  } else {
    Expr::Real(0.2)
  };
  options.push(rule(
    "DefaultBaseStyle",
    Expr::List(
      vec![
        Expr::String("Graphics".into()),
        color.clone(),
        call1("FaceForm", call1("Opacity", face_opacity)),
        call1("Thickness", Expr::Real(0.006)),
        call1("PointSize", Expr::Real(0.018)),
        call1(
          "EdgeForm",
          Expr::List(vec![call1("Thickness", Expr::Real(0.004)), color].into()),
        ),
      ]
      .into(),
    ),
  ));
  Ok(call(
    "Graphics",
    vec![Expr::List(content.into()), Expr::List(options.into())],
  ))
}

/// HighlightImage with a mask image: the marks are drawn into a copy of the
/// image's pixels.
fn highlight_image_raster(
  args: &[Expr],
  eval_fn: &dyn Fn(&Expr) -> Result<Expr, InterpreterError>,
) -> Result<Expr, InterpreterError> {
  let echo = || Ok(unevaluated("HighlightImage", args));
  let Some(Expr::Image { width, height, .. }) = args.first() else {
    return echo();
  };
  let (w, h) = (*width as f64, *height as f64);
  let mut prims = Vec::new();
  for mark in &args[1..] {
    if !matches!(mark, Expr::Rule { .. } | Expr::RuleDelayed { .. }) {
      highlight_primitives(mark, &mut prims);
    }
  }
  let call = |name: &str, args: Vec<Expr>| call(name, args);
  let pair =
    |a: f64, b: f64| Expr::List(vec![Expr::Real(a), Expr::Real(b)].into());
  let rule = |k: &str, v: Expr| rule_expr(id_expr(k), v);
  let mut content = vec![call(
    "Raster",
    vec![
      // `Raster` lists its rows bottom-first, `ImageData` top-first.
      call("Reverse", vec![call("ImageData", vec![args[0].clone()])]),
      Expr::List(vec![pair(0.0, 0.0), pair(w, h)].into()),
    ],
  )];
  content.extend(prims);
  let graphics = call(
    "Graphics",
    vec![
      Expr::List(content.into()),
      rule(
        "PlotRange",
        Expr::List(vec![pair(0.0, w), pair(0.0, h)].into()),
      ),
      rule("ImageSize", pair(w, h)),
      rule("PlotRangePadding", id_expr("None")),
      rule("ImagePadding", Expr::Integer(0)),
    ],
  );
  eval_fn(&call("Rasterize", vec![graphics]))
}

/// `Inpaint[image, mask]` — fills the pixels the mask marks (nonzero) from
/// their surroundings by diffusion: each masked pixel repeatedly becomes the
/// mean of its eight neighbors (Method -> "Diffusion", the heat-equation
/// fill) for `MaxIterations` sweeps (default 200). The mask is an image or
/// a matrix of the image's size.
pub fn inpaint_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let Some(Expr::Image {
    color_space,
    display_size,
    width,
    height,
    channels,
    data,
    image_type,
  }) = args.first()
  else {
    return Ok(unevaluated("Inpaint", args));
  };
  let (w, h, ch) = (*width as usize, *height as usize, *channels as usize);
  let mask: Vec<bool> = match args.get(1) {
    Some(Expr::Image {
      width: mw,
      height: mh,
      channels: mch,
      data: md,
      ..
    }) if *mw as usize == w && *mh as usize == h => {
      let mch = *mch as usize;
      (0..w * h)
        .map(|i| (0..mch).any(|c| md[i * mch + c] > 0.0))
        .collect()
    }
    Some(Expr::List(rows)) if rows.len() == h => {
      let mut m = Vec::with_capacity(w * h);
      for row in rows {
        let Expr::List(cells) = row else {
          return Ok(unevaluated("Inpaint", args));
        };
        if cells.len() != w {
          return Ok(unevaluated("Inpaint", args));
        }
        for c in cells {
          m.push(
            crate::functions::math_ast::try_eval_to_f64(c)
              .is_some_and(|v| v != 0.0),
          );
        }
      }
      m
    }
    _ => return Ok(unevaluated("Inpaint", args)),
  };
  let iterations = args[2..]
    .iter()
    .find_map(|o| match o {
      Expr::Rule { pattern, replacement }
        if matches!(pattern.as_ref(), Expr::Identifier(n) if n == "MaxIterations") =>
      {
        match replacement.as_ref() {
          Expr::Integer(n) if *n >= 0 => Some(*n as usize),
          _ => None,
        }
      }
      _ => None,
    })
    .unwrap_or(200);
  let mut out: Vec<f64> = data.as_ref().clone();
  // Masked pixels start from the mean of the known ones, so the diffusion
  // has a neutral starting point.
  for c in 0..ch {
    let (sum, count) = (0..w * h)
      .filter(|&i| !mask[i])
      .fold((0.0, 0usize), |(s, n), i| (s + data[i * ch + c], n + 1));
    let mean = if count > 0 { sum / count as f64 } else { 0.0 };
    for i in 0..w * h {
      if mask[i] {
        out[i * ch + c] = mean;
      }
    }
  }
  let masked: Vec<usize> = (0..w * h).filter(|&i| mask[i]).collect();
  for _ in 0..iterations {
    let prev = out.clone();
    for &i in &masked {
      let (x, y) = (i % w, i / w);
      let mut neighbors = Vec::with_capacity(8);
      for dy in -1i64..=1 {
        for dx in -1i64..=1 {
          let (nx, ny) = (x as i64 + dx, y as i64 + dy);
          if (dx, dy) != (0, 0)
            && nx >= 0
            && ny >= 0
            && (nx as usize) < w
            && (ny as usize) < h
          {
            neighbors.push(ny as usize * w + nx as usize);
          }
        }
      }
      for c in 0..ch {
        let s: f64 = neighbors.iter().map(|&j| prev[j * ch + c]).sum();
        out[i * ch + c] = s / neighbors.len().max(1) as f64;
      }
    }
  }
  Ok(Expr::Image {
    color_space: *color_space,
    display_size: *display_size,
    width: *width,
    height: *height,
    channels: *channels,
    data: Arc::new(out),
    image_type: *image_type,
  })
}

/// ImageLines[image] / ImageLines[image, t] / ImageLines[image, t, MaxFeatures -> n]
/// — straight lines through the foreground pixels of `image`, found with a
/// Hough transform and returned as `{{x1, y1}, {x2, y2}}` pairs where the
/// ends lie on the image border (image coordinates, origin bottom-left),
/// strongest first. `t` is the minimum number of votes as a fraction of the
/// strongest line (default 0.5). `MaxFeatures -> n` keeps the n strongest.
pub fn image_lines_ast(all_args: &[Expr]) -> Result<Expr, InterpreterError> {
  let option_start = all_args
    .iter()
    .position(|a| matches!(a, Expr::Rule { .. } | Expr::RuleDelayed { .. }))
    .unwrap_or(all_args.len());
  let (args, opts) = all_args.split_at(option_start);
  let mut max_features: Option<usize> = None;
  for o in opts {
    match o {
      Expr::Rule {
        pattern,
        replacement,
      }
      | Expr::RuleDelayed {
        pattern,
        replacement,
      } => match (pattern.as_ref(), replacement.as_ref()) {
        (Expr::Identifier(k), Expr::Integer(n)) if k == "MaxFeatures" => {
          max_features = Some((*n).max(0) as usize);
        }
        (Expr::Identifier(k), Expr::Identifier(a))
          if k == "MaxFeatures" && a == "All" => {}
        _ => return Ok(unevaluated("ImageLines", all_args)),
      },
      _ => return Ok(unevaluated("ImageLines", all_args)),
    }
  }
  let Some(Expr::Image {
    width,
    height,
    channels,
    data,
    ..
  }) = args.first()
  else {
    return Ok(unevaluated("ImageLines", all_args));
  };
  let min_fraction = match args.get(1) {
    None => 0.5,
    Some(t) => match crate::functions::math_ast::try_eval_to_f64(t) {
      Some(v) if (0.0..=1.0).contains(&v) => v,
      _ => return Ok(unevaluated("ImageLines", all_args)),
    },
  };
  if args.len() > 2 {
    return Ok(unevaluated("ImageLines", all_args));
  }

  let w = *width as usize;
  let h = *height as usize;
  let ch = *channels as usize;
  let (wf, hf) = (w as f64, h as f64);

  // Foreground pixels in image coordinates (pixel centers, y upwards).
  let mut points: Vec<(f64, f64)> = Vec::new();
  for row in 0..h {
    for col in 0..w {
      let i = row * w + col;
      let v = if ch >= 3 {
        let b = i * ch;
        0.299 * data[b] + 0.587 * data[b + 1] + 0.114 * data[b + 2]
      } else {
        data[i * ch]
      };
      if v > 0.5 {
        points.push((col as f64 + 0.5, hf - row as f64 - 0.5));
      }
    }
  }
  if points.is_empty() {
    return Ok(Expr::List(vec![].into()));
  }

  const THETA_STEPS: usize = 180;
  let diagonal = wf.hypot(hf);
  let rho_bins = (2.0 * diagonal).ceil() as usize + 1;
  let trig: Vec<(f64, f64)> = (0..THETA_STEPS)
    .map(|k| {
      let t = std::f64::consts::PI * k as f64 / THETA_STEPS as f64;
      (t.cos(), t.sin())
    })
    .collect();
  let mut acc = vec![0u32; THETA_STEPS * rho_bins];
  for &(x, y) in &points {
    for (k, &(c, s)) in trig.iter().enumerate() {
      let rho = x * c + y * s + diagonal;
      acc[k * rho_bins + rho.round() as usize] += 1;
    }
  }

  // Local maxima of the accumulator, strongest first.
  let at = |k: i64, r: i64| -> u32 {
    if r < 0 || r >= rho_bins as i64 {
      return 0;
    }
    let kk = k.rem_euclid(THETA_STEPS as i64) as usize;
    // Wrapping theta by pi mirrors rho.
    let rr = if k < 0 || k >= THETA_STEPS as i64 {
      rho_bins as i64 - 1 - r
    } else {
      r
    };
    acc[kk * rho_bins + rr as usize]
  };
  let mut peaks: Vec<(u32, usize, usize)> = Vec::new();
  for k in 0..THETA_STEPS {
    for r in 0..rho_bins {
      let v = acc[k * rho_bins + r];
      if v == 0 {
        continue;
      }
      let is_peak = (-2i64..=2).all(|dk| {
        (-2i64..=2).all(|dr| {
          (dk == 0 && dr == 0) || {
            let n = at(k as i64 + dk, r as i64 + dr);
            n < v || (n == v && (dk, dr) > (0, 0))
          }
        })
      });
      if is_peak {
        peaks.push((v, k, r));
      }
    }
  }
  peaks.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
  let strongest = peaks.first().map_or(0, |p| p.0) as f64;
  let cutoff = (strongest * min_fraction).max(2.0);

  let mut lines = Vec::new();
  for &(votes, k, r) in &peaks {
    if (votes as f64) < cutoff || max_features.is_some_and(|n| lines.len() >= n)
    {
      break;
    }
    let (mut c, mut s) = trig[k];
    let mut rho = r as f64 - diagonal;
    // Refine the binned estimate with a total-least-squares fit through
    // the pixels lying within a pixel of it.
    for tolerance in [1.0, 0.6, 0.6] {
      let near: Vec<(f64, f64)> = points
        .iter()
        .copied()
        .filter(|&(x, y)| (x * c + y * s - rho).abs() <= tolerance)
        .collect();
      if near.len() >= 2 {
        let n = near.len() as f64;
        let mx = near.iter().map(|p| p.0).sum::<f64>() / n;
        let my = near.iter().map(|p| p.1).sum::<f64>() / n;
        let sxx = near.iter().map(|p| (p.0 - mx).powi(2)).sum::<f64>();
        let syy = near.iter().map(|p| (p.1 - my).powi(2)).sum::<f64>();
        let sxy = near.iter().map(|p| (p.0 - mx) * (p.1 - my)).sum::<f64>();
        // Normal direction of the principal axis' complement.
        let angle =
          0.5 * (2.0 * sxy).atan2(sxx - syy) + std::f64::consts::FRAC_PI_2;
        let (nc, ns) = (angle.cos(), angle.sin());
        // Keep the normal on the same side as the binned one.
        let sign = if nc * c + ns * s < 0.0 { -1.0 } else { 1.0 };
        c = sign * nc;
        s = sign * ns;
        rho = mx * c + my * s;
      }
    }
    // Intersect x c + y s = rho with the border of [0, w] x [0, h].
    let mut ends: Vec<(f64, f64)> = Vec::new();
    let mut add = |p: (f64, f64)| {
      if !ends
        .iter()
        .any(|q| (q.0 - p.0).abs() < 1e-9 && (q.1 - p.1).abs() < 1e-9)
      {
        ends.push(p);
      }
    };
    let eps = 1e-9;
    if s.abs() > 1e-12 {
      for x in [0.0, wf] {
        let y = (rho - x * c) / s;
        if (-eps..=hf + eps).contains(&y) {
          add((x, y.clamp(0.0, hf)));
        }
      }
    }
    if c.abs() > 1e-12 {
      for y in [0.0, hf] {
        let x = (rho - y * s) / c;
        if (-eps..=wf + eps).contains(&x) {
          add((x.clamp(0.0, wf), y));
        }
      }
    }
    if ends.len() < 2 {
      continue;
    }
    ends.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let pt =
      |p: (f64, f64)| Expr::List(vec![Expr::Real(p.0), Expr::Real(p.1)].into());
    // Each found line is a `Line` primitive, as in wolframscript.
    lines.push(call(
      "Line",
      vec![Expr::List(
        vec![pt(ends[0]), pt(ends[ends.len() - 1])].into(),
      )],
    ));
  }
  Ok(Expr::List(lines.into()))
}

/// The number of color channels of a color space, `None` when the space
/// is unknown (an `Automatic` image has no alpha channel to tell apart).
fn color_space_channels(space: Option<&str>) -> Option<u8> {
  match space? {
    "Grayscale" => Some(1),
    "CMYK" => Some(4),
    _ => Some(3),
  }
}

/// Whether the image's last channel is an alpha channel: one past what its
/// (explicit) color space needs.
fn has_alpha_channel(channels: u8, space: Option<&str>) -> bool {
  color_space_channels(space).is_some_and(|n| channels == n + 1)
}

/// AlphaChannel of something other than an image: a color directive gives
/// its opacity (1 when it has none), graphics and videos stay as they are,
/// and anything else is reported.
fn alpha_of_non_image(args: &[Expr]) -> Expr {
  let a = &args[0];
  // The channel count of each color directive without its opacity.
  let opaque_channels = match a {
    Expr::FunctionCall { name, .. } => match name.as_str() {
      "GrayLevel" => Some(1),
      "RGBColor" | "Hue" | "XYZColor" | "LABColor" | "LCHColor"
      | "LUVColor" => Some(3),
      "CMYKColor" => Some(4),
      _ => None,
    },
    _ => None,
  };
  if let (Some(n), Expr::FunctionCall { args: c, .. }) = (opaque_channels, a) {
    let alpha = c.get(n).cloned().unwrap_or(Expr::Integer(1));
    let numeric =
      crate::evaluator::evaluate_expr_to_expr(&Expr::FunctionCall {
        name: "N".to_string(),
        args: vec![alpha].into(),
      });
    return numeric.unwrap_or_else(|_| unevaluated("AlphaChannel", args));
  }
  if !matches!(a, Expr::FunctionCall { name, .. }
    if matches!(name.as_str(), "Graphics" | "Graphics3D" | "Image3D" | "Video"))
  {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "AlphaChannel::imginv: Expecting an image, a video, graphics or a \
       color directive instead of ",
      a,
      ".",
    ));
  }
  unevaluated("AlphaChannel", args)
}

/// AlphaChannel[image]: the opacity of each pixel as a one-channel image
/// (all ones for an image without an alpha channel).
pub fn alpha_channel_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let Expr::Image {
    width,
    height,
    channels,
    data,
    color_space,
    ..
  } = &args[0]
  else {
    return Ok(alpha_of_non_image(args));
  };
  let ch = *channels as usize;
  let n = (*width as usize) * (*height as usize);
  let alpha: Vec<f64> = if has_alpha_channel(*channels, *color_space) {
    (0..n).map(|i| data[i * ch + ch - 1]).collect()
  } else {
    vec![1.0; n]
  };
  Ok(Expr::Image {
    width: *width,
    height: *height,
    channels: 1,
    data: std::sync::Arc::new(alpha),
    image_type: crate::syntax::ImageType::Real32,
    color_space: None,
    display_size: None,
  })
}

/// RemoveAlphaChannel[image] drops the alpha channel;
/// RemoveAlphaChannel[image, color] first composites the image over a
/// background of that color. An image without one is returned as is.
pub fn remove_alpha_channel_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let Expr::Image {
    width,
    height,
    channels,
    data,
    color_space,
    display_size,
    ..
  } = &args[0]
  else {
    return Ok(unevaluated("RemoveAlphaChannel", args));
  };
  if !has_alpha_channel(*channels, *color_space) {
    return Ok(args[0].clone());
  }
  let ch = *channels as usize;
  let colors = ch - 1;
  let background: Option<Vec<f64>> = match args.get(1) {
    None => None,
    Some(c) => {
      let Some(col) = crate::functions::graphics::parse_color(c) else {
        return Ok(unevaluated("RemoveAlphaChannel", args));
      };
      Some(if colors == 1 {
        vec![0.299 * col.r + 0.587 * col.g + 0.114 * col.b]
      } else {
        vec![col.r, col.g, col.b]
      })
    }
  };
  let n = (*width as usize) * (*height as usize);
  let mut out = Vec::with_capacity(n * colors);
  for i in 0..n {
    let px = &data[i * ch..(i + 1) * ch];
    let a = px[ch - 1];
    for k in 0..colors {
      out.push(match &background {
        Some(bg) => px[k] * a + bg.get(k).copied().unwrap_or(0.0) * (1.0 - a),
        None => px[k],
      });
    }
  }
  Ok(Expr::Image {
    width: *width,
    height: *height,
    channels: colors as u8,
    data: std::sync::Arc::new(out),
    image_type: crate::syntax::ImageType::Real32,
    color_space: *color_space,
    display_size: *display_size,
  })
}

/// SetAlphaChannel[image] gives the image an opaque alpha channel;
/// SetAlphaChannel[image, a] one with opacity `a` (a number, or a
/// grayscale image of the same size). An existing alpha channel is replaced.
pub fn set_alpha_channel_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  // A color directive takes the opacity as its alpha component (opaque by
  // default): `SetAlphaChannel[Red, 0.5]` is `RGBColor[1, 0, 0, 0.5]`.
  if let Expr::FunctionCall { name, args: comps } = &args[0]
    && let Some((colors, pad)) = match name.as_str() {
      "RGBColor" => Some((3, 0)),
      "GrayLevel" => Some((1, 0)),
      "Hue" => Some((3, 1)),
      "CMYKColor" => Some((4, 0)),
      _ => None,
    }
    && (1..=colors + 1).contains(&comps.len())
  {
    let alpha = match args.get(1) {
      None => Expr::Integer(1),
      Some(a) => match crate::functions::math_ast::try_eval_to_f64(a) {
        Some(v)
          if (0.0..=1.0).contains(&v)
            && crate::functions::predicate_ast::is_numeric_q(a) =>
        {
          Expr::Real(v)
        }
        _ => {
          crate::emit_message(&crate::syntax::format_message_with_expr(
            "SetAlphaChannel::invalpha2: Expecting a number between 0 and 1 \
             for the alpha channel specification instead of ",
            a,
            ".",
          ));
          return Ok(unevaluated("SetAlphaChannel", args));
        }
      },
    };
    let mut color: Vec<Expr> = comps.iter().take(colors).cloned().collect();
    while color.len() < colors {
      color.push(Expr::Integer(pad));
    }
    color.push(alpha);
    return Ok(Expr::FunctionCall {
      name: name.clone(),
      args: color.into(),
    });
  }
  let Expr::Image {
    width,
    height,
    channels,
    data,
    color_space,
    display_size,
    ..
  } = &args[0]
  else {
    return Ok(unevaluated("SetAlphaChannel", args));
  };
  let ch = *channels as usize;
  let colors = if has_alpha_channel(*channels, *color_space) {
    ch - 1
  } else {
    ch
  };
  let space = color_space.or(match colors {
    1 => Some("Grayscale"),
    3 => Some("RGB"),
    _ => None,
  });
  let n = (*width as usize) * (*height as usize);
  let alpha = |i: usize| -> Option<f64> {
    match args.get(1) {
      None => Some(1.0),
      // An alpha image of another size sits centered on the image, zero
      // outside it.
      Some(Expr::Image {
        width: aw,
        height: ah,
        channels: ac,
        data: ad,
        ..
      }) => {
        let (w, h) = (*width as i64, *height as i64);
        let (aw, ah) = (*aw as i64, *ah as i64);
        // Offsets from the bottom-left corner, rounded half to even.
        let half_even = |d: i64| (d as f64 / 2.0).round_ties_even() as i64;
        let bottom = half_even(h - ah);
        let top = h - ah - bottom;
        let left = half_even(w - aw);
        let (r, c) = ((i as i64) / w, (i as i64) % w);
        let (ar, acol) = (r - top, c - left);
        Some(if (0..ah).contains(&ar) && (0..aw).contains(&acol) {
          ad[((ar * aw + acol) as usize) * (*ac as usize)]
        } else {
          0.0
        })
      }
      Some(v) => {
        // A real alpha is stored in single precision.
        crate::functions::math_ast::try_eval_to_f64(v).map(|a| a as f32 as f64)
      }
    }
  };
  let mut out = Vec::with_capacity(n * (colors + 1));
  for i in 0..n {
    out.extend_from_slice(&data[i * ch..i * ch + colors]);
    match alpha(i) {
      Some(a) => out.push(a),
      None => return Ok(unevaluated("SetAlphaChannel", args)),
    }
  }
  Ok(Expr::Image {
    width: *width,
    height: *height,
    channels: (colors + 1) as u8,
    data: std::sync::Arc::new(out),
    image_type: crate::syntax::ImageType::Real32,
    color_space: space,
    display_size: *display_size,
  })
}

/// DeleteSmallComponents[image] / DeleteSmallComponents[image, n]: the
/// image with its small morphological components set to background — those
/// of at most `n` pixels, or by default those smaller than the mean
/// component size.
fn delete_small_image_components(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let held = || Ok(unevaluated("DeleteSmallComponents", args));
  if args.is_empty() || args.len() > 2 {
    return held();
  }
  let limit = match args.get(1) {
    None => None,
    Some(Expr::Integer(n)) if *n >= 0 => Some(*n as usize),
    Some(_) => return held(),
  };
  let labels_expr = crate::evaluator::evaluate_expr_to_expr(&call(
    "MorphologicalComponents",
    vec![args[0].clone()],
  ))?;
  let Expr::List(rows) = &labels_expr else {
    return held();
  };
  let labels: Vec<Vec<i128>> = match rows
    .iter()
    .map(|r| match r {
      Expr::List(cs) => cs
        .iter()
        .map(|c| match c {
          Expr::Integer(n) => Some(*n),
          _ => None,
        })
        .collect::<Option<Vec<_>>>(),
      _ => None,
    })
    .collect::<Option<Vec<_>>>()
  {
    Some(l) => l,
    None => return held(),
  };
  let mut counts: std::collections::BTreeMap<i128, usize> =
    std::collections::BTreeMap::new();
  for &l in labels.iter().flatten() {
    if l != 0 {
      *counts.entry(l).or_default() += 1;
    }
  }
  if counts.is_empty() {
    return Ok(args[0].clone());
  }
  let mean = counts.values().sum::<usize>() as f64 / counts.len() as f64;
  let removed = |l: i128| {
    l != 0
      && match limit {
        Some(n) => counts[&l] <= n,
        None => (counts[&l] as f64) < mean,
      }
  };
  match &args[0] {
    Expr::Image {
      color_space,
      display_size,
      width,
      height,
      channels,
      data,
      image_type,
    } => {
      let (w, ch) = (*width as usize, *channels as usize);
      let mut out = data.as_ref().clone();
      for (r, row) in labels.iter().enumerate() {
        for (c, &l) in row.iter().enumerate() {
          if removed(l) {
            let base = (r * w + c) * ch;
            for v in &mut out[base..base + ch] {
              *v = 0.0;
            }
          }
        }
      }
      Ok(Expr::Image {
        color_space: *color_space,
        display_size: *display_size,
        width: *width,
        height: *height,
        channels: *channels,
        data: Arc::new(out),
        image_type: *image_type,
      })
    }
    _ => held(),
  }
}

/// Whether `e` is a nonempty list whose leaves are all numbers.
pub(crate) fn is_numeric_array(e: &Expr) -> bool {
  fn leaves(e: &Expr, pred: &dyn Fn(&Expr) -> bool) -> bool {
    match e {
      Expr::List(items) => {
        !items.is_empty() && items.iter().all(|i| leaves(i, pred))
      }
      other => pred(other),
    }
  }
  matches!(e, Expr::List(_))
    && leaves(e, &crate::functions::predicate_ast::is_numeric_q)
}

/// Whether `e` is a label matrix (or vector): a nonempty rectangular list
/// of integers.
pub(crate) fn is_label_array(e: &Expr) -> bool {
  fn leaves(e: &Expr, depth: usize) -> bool {
    match e {
      Expr::List(items) if depth < 2 => {
        !items.is_empty() && items.iter().all(|i| leaves(i, depth + 1))
      }
      other => matches!(other, Expr::Integer(_) | Expr::BigInteger(_)),
    }
  }
  matches!(e, Expr::List(_)) && leaves(e, 0)
}

/// The `labimginv` message for input to a function of a binary image or
/// label matrix that is neither. A label matrix is valid input that is not
/// computed yet, so it stays unevaluated without a message.
fn reject_label_image(name: &str, arg: &Expr) {
  let graphics = matches!(arg, Expr::FunctionCall { name, .. }
    if name == "Graphics" || name == "Graphics3D");
  if !is_label_array(arg) && !graphics {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      &format!("{name}::labimginv: "),
      arg,
      " is not a valid image nor label matrix.",
    ));
  }
}
