import 'package:flutter/services.dart';

import '../core/channels/image_processing_channel.dart';
import '../core/models/handwriting_method.dart';
import '../core/models/page_filter.dart';
import '../core/utils/temp_paths.dart';

/// App-level exception surfaced from the native pipeline (wraps [PlatformException]).
class ImageProcessingException implements Exception {
  ImageProcessingException(this.message);
  final String message;

  @override
  String toString() => message;
}

/// Typed façade over [ImageProcessingChannel] — allocates temp output paths and converts
/// [PlatformException]s from the native side into [ImageProcessingException].
class ImageProcessingService {
  Future<String> sharpen(String inputPath) => _run(() async {
        final outputPath = await TempPaths.next('sharpened.png');
        return ImageProcessingChannel.sharpen(inputPath: inputPath, outputPath: outputPath);
      });

  Future<String> removeShadow(String inputPath, {PageFilter filter = PageFilter.bright}) => _run(() async {
        final outputPath = await TempPaths.next('shadow_removed.png');
        return ImageProcessingChannel.removeShadow(inputPath: inputPath, outputPath: outputPath, filter: filter.native);
      });

  /// Squares a cropped page that is nearly A4 to exactly A4 (see [ImageProcessingChannel.fitPaper]).
  Future<String> fitPaper(String inputPath) => _run(() async {
        final outputPath = await TempPaths.next('paper.png');
        return ImageProcessingChannel.fitPaper(inputPath: inputPath, outputPath: outputPath);
      });

  /// Converts a picture picked from outside the app into the pipeline's upright PNG (lossless: no
  /// second JPEG pass over the ink colours).
  Future<String> importImage(String inputPath) => _run(() async {
        final outputPath = await TempPaths.next('imported.png');
        return ImageProcessingChannel.importImage(inputPath: inputPath, outputPath: outputPath);
      });

  /// The pages of the PDF at [inputPath] as images in the pipeline's format (see
  /// [ImageProcessingChannel.renderPdf]).
  Future<List<String>> renderPdf(String inputPath) => _run(() async {
        final prefix = await TempPaths.next('pdf');
        final slash = prefix.lastIndexOf('/');
        return ImageProcessingChannel.renderPdf(
          inputPath: inputPath,
          outputDir: prefix.substring(0, slash),
          prefix: prefix.substring(slash + 1),
        );
      });

  /// Cuts the sheet out of a photographed page (see [ImageProcessingChannel.cropToPage]): the
  /// desk / hand around it goes, the outline is squared.
  Future<String> cropToPage(String inputPath) => _run(() async {
        final outputPath = await TempPaths.next('cropped.png');
        return ImageProcessingChannel.cropToPage(inputPath: inputPath, outputPath: outputPath);
      });

  /// Squares a photographed page to its printed rules / text rows (see
  /// [ImageProcessingChannel.straighten]) so the handwriting analysis sees level lines.
  Future<String> straighten(String inputPath) => _run(() async {
        final outputPath = await TempPaths.next('straightened.png');
        return ImageProcessingChannel.straighten(inputPath: inputPath, outputPath: outputPath);
      });

  /// Rotates by 90°-steps (1 = 90° CW, 2 = 180°, 3 = 90° CCW). Document scanners crop the page
  /// rectangle correctly but don't know which edge is "up" for reading, so this lets the user
  /// fix orientation by hand.
  Future<String> rotate(String inputPath, {required int quarterTurnsClockwise}) => _run(() async {
        final outputPath = await TempPaths.next('rotated.png');
        return ImageProcessingChannel.rotate(
          inputPath: inputPath,
          outputPath: outputPath,
          quarterTurnsClockwise: quarterTurnsClockwise,
        );
      });

  /// Builds the handwriting mask for [inputPath] with [method]. [sensitivity] (0-1, higher =
  /// erase more) is mapped onto each method's own knob: the colour method's required colour
  /// difference from print, the model's probability threshold.
  Future<HandwritingMaskResult> detectHandwritingMask(
    String inputPath, {
    required HandwritingMethod method,
    required double sensitivity,
  }) =>
      _run(() async {
        final s = sensitivity.clamp(0.0, 1.0);
        final maskPath = await TempPaths.next('handwriting_mask.png');
        return switch (method) {
          HandwritingMethod.inkColor => ImageProcessingChannel.inkColorMask(
              inputPath: inputPath,
              maskPath: maskPath,
              colorDelta: 0.08 - 0.06 * s,
            ),
          HandwritingMethod.segmentation => ImageProcessingChannel.segmentationMask(
              inputPath: inputPath,
              maskPath: maskPath,
              threshold: 0.8 - 0.6 * s,
              colorDelta: 0.08 - 0.06 * s,
            ),
        };
      });

  Future<HandwritingMaskResult> applyMaskStrokes(String maskPath, List<MaskStroke> strokes) => _run(() async {
        final outputPath = await TempPaths.next('handwriting_mask_edited.png');
        return ImageProcessingChannel.applyMaskStrokes(
          maskPath: maskPath,
          outputPath: outputPath,
          strokes: strokes,
        );
      });

  /// Erases the mask's handwriting from [inputPath]; [analysisPath] is the page the mask was
  /// detected on.
  Future<String> eraseWithMask(String inputPath, {required String analysisPath, required String maskPath}) =>
      _run(() async {
        final outputPath = await TempPaths.next('erased.png');
        return ImageProcessingChannel.eraseWithMask(
          inputPath: inputPath,
          analysisPath: analysisPath,
          maskPath: maskPath,
          outputPath: outputPath,
        );
      });

  /// Erases the mask's handwriting from [inputPath] in passes (see
  /// [ImageProcessingChannel.eraseHandwriting]); later passes re-detect with [method] at
  /// [sensitivity], mapped as in [detectHandwritingMask]. [analysisPath] is the page the mask was
  /// detected on.
  Future<String> eraseHandwriting(
    String inputPath, {
    required String analysisPath,
    required String maskPath,
    required HandwritingMethod method,
    required double sensitivity,
  }) =>
      _run(() async {
        final s = sensitivity.clamp(0.0, 1.0);
        final outputPath = await TempPaths.next('erased.png');
        return ImageProcessingChannel.eraseHandwriting(
          inputPath: inputPath,
          analysisPath: analysisPath,
          maskPath: maskPath,
          outputPath: outputPath,
          useModel: method == HandwritingMethod.segmentation,
          threshold: 0.8 - 0.6 * s,
          colorDelta: 0.08 - 0.06 * s,
        );
      });

  Future<T> _run<T>(Future<T> Function() action) async {
    try {
      return await action();
    } on PlatformException catch (e) {
      throw ImageProcessingException(e.message ?? e.code);
    }
  }
}
