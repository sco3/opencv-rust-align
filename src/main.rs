use clap::Parser;
use opencv::prelude::*;
use opencv::{core, imgcodecs, imgproc, photo};
use std::io;

#[derive(Parser, Debug)]
#[command(name = "align")]
#[command(about = "Align multiple images using OpenCV MTB algorithm")]
struct Args {
    /// Input images to align
    #[arg(required = true)]
    images: Vec<String>,

    /// Output directory for aligned images
    #[arg(short, long, default_value = "aligned")]
    output_dir: String,

    /// Calculate shift between images
    #[arg(short, long)]
    calc_shift: bool,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();

    if args.images.len() < 2 {
        eprintln!("Error: At least 2 images are required for alignment");
        std::process::exit(1);
    }

    // Load images
    let mut images = core::Vector::<core::Mat>::new();
    for path in &args.images {
        println!("Loading: {}", path);
        let img = imgcodecs::imread(path, imgcodecs::IMREAD_COLOR)?;
        if img.empty() {
            eprintln!("Error: Failed to load image or empty image: {}", path);
            std::process::exit(1);
        }
        images.push(img);
    }

    // Keep a copy of original images as grayscale for calculate_shift
    let mut original_images_gray = core::Vector::<core::Mat>::new();
    for img in images.iter() {
        let mut gray = core::Mat::default();
        imgproc::cvt_color(&img, &mut gray, imgproc::COLOR_BGR2GRAY, 0, core::AlgorithmHint::ALGO_HINT_DEFAULT)?;
        original_images_gray.push(gray);
    }

    // Create MTB aligner (Median Threshold Bitmap)
    // Parameters: max_bits, exclude_range, cut
    let mut align_mtb = photo::create_align_mtb(6, 1, true)?;

    // Process and align images
    let mut aligned_images = core::Vector::<core::Mat>::new();
    AlignMTBTrait::process(&mut align_mtb, &images, &mut aligned_images)?;

    // Calculate and print shifts if requested
    if args.calc_shift {
        println!("\nShifts between images:");
        // Calculate shift for each image relative to the first (reference) image
        for i in 1..original_images_gray.len() {
            let shift = align_mtb.calculate_shift(&original_images_gray.get(0)?, &original_images_gray.get(i)?)?;
            println!("  Image {} relative to image 0: dx={}, dy={}", i, shift.x, shift.y);
        }
    }

    // 1. Создаем объект слияния
    // Parameters: contrast_weight, saturation_weight, exposure_weight (default values are 1.0)
    let mut merge_mertens = photo::create_merge_mertens(1.0, 1.0, 1.0)?;

    // 2. Сливаем изображения
    let mut hdr_result = core::Mat::default();
    photo::MergeMertensTrait::process(&mut merge_mertens, &aligned_images, &mut hdr_result)?;

    // 3. Результат будет в формате 32-bit float (HDR).
    // Чтобы сохранить или вывести на экран, его нужно "проявить" (Tone Mapping).

    // Create tone mapping operator to convert HDR to LDR
    let mut tonemap = photo::create_tonemap_reinhard(1.0, 0.0, 0.0, 0.0)?;
    let mut ldr_result = core::Mat::default();
    tonemap.process(&hdr_result, &mut ldr_result)?;

    // Convert from 32-bit float to 8-bit for saving
    let mut ldr_result_8u = core::Mat::default();
    ldr_result.convert_to(&mut ldr_result_8u, core::CV_8UC3, 255.0, 0.0)?;

    // Create output directory
    std::fs::create_dir_all(&args.output_dir).map_err(|e: io::Error| e.to_string())?;

    // Save merged result
    let params = core::Vector::<i32>::new();
    let merged_output_path = format!("{}/merged.png", args.output_dir);
    println!("Saving merged result: {}", merged_output_path);
    imgcodecs::imwrite(&merged_output_path, &ldr_result_8u, &params)?;
    for (i, aligned) in aligned_images.iter().enumerate() {
        let output_path = format!(
            "{}/aligned_{}",
            args.output_dir,
            std::path::Path::new(&args.images[i])
                .file_name()
                .unwrap_or_default()
                .to_string_lossy()
        );
        println!("Saving: {}", output_path);
        imgcodecs::imwrite(&output_path, &aligned, &params)?;
    }

    println!("\nSuccessfully aligned {} images to '{}'", aligned_images.len(), args.output_dir);
    Ok(())
}
