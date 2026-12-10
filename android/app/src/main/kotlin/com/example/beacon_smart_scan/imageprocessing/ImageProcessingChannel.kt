package com.example.beacon_smart_scan.imageprocessing

import android.content.Context
import android.os.Handler
import android.os.Looper
import io.flutter.embedding.engine.FlutterEngine
import io.flutter.plugin.common.MethodCall
import io.flutter.plugin.common.MethodChannel
import java.util.concurrent.Executors
import org.opencv.android.OpenCVLoader

/** Errors thrown by the native image-processing pipeline, mapped 1:1 to a [MethodChannel.Result.error] code. */
class ImageProcessingException(val code: String, message: String) : Exception(message)

/**
 * Bridges Dart to the native OpenCV pipeline via a single MethodChannel.
 * Every call is dispatched onto [executor] (never the platform/UI thread) since these are
 * multi-hundred-ms to multi-second operations on full-resolution scan images.
 */
object ImageProcessingChannel {
    private const val CHANNEL_NAME = "beacon_smart_scan/image_processing"
    private val executor = Executors.newSingleThreadExecutor()
    private val mainHandler = Handler(Looper.getMainLooper())
    @Volatile private var openCvLoaded = false
    private lateinit var appContext: Context

    fun register(flutterEngine: FlutterEngine, context: Context) {
        appContext = context.applicationContext
        val channel = MethodChannel(flutterEngine.dartExecutor.binaryMessenger, CHANNEL_NAME)
        channel.setMethodCallHandler { call, result ->
            executor.execute {
                try {
                    ensureOpenCvLoaded()
                    val response = handle(call)
                    mainHandler.post { result.success(response) }
                } catch (e: ImageProcessingException) {
                    mainHandler.post { result.error(e.code, e.message, null) }
                } catch (e: OutOfMemoryError) {
                    // an Error, not an Exception: uncaught it kills the process instead of failing the call
                    mainHandler.post { result.error("OUT_OF_MEMORY", "Không đủ bộ nhớ để xử lý ảnh này", null) }
                } catch (e: Exception) {
                    mainHandler.post { result.error("PROCESSING_FAILED", e.message, null) }
                }
            }
        }
    }

    private fun ensureOpenCvLoaded() {
        if (openCvLoaded) return
        if (!OpenCVLoader.initLocal()) {
            throw ImageProcessingException("PROCESSING_FAILED", "Không thể khởi tạo thư viện OpenCV")
        }
        openCvLoaded = true
    }

    private fun handle(call: MethodCall): Any {
        return when (call.method) {
            "sharpen" ->
                Sharpener.sharpen(
                    requirePath(call, "inputPath"),
                    requirePath(call, "outputPath"),
                    requireDouble(call, "amount", 1.5),
                    requireDouble(call, "radius", 3.0),
                )
            "cropToPage" ->
                PageCropper.cropToPage(
                    requirePath(call, "inputPath"),
                    requirePath(call, "outputPath"),
                )
            "straighten" ->
                Straightener.straighten(
                    requirePath(call, "inputPath"),
                    requirePath(call, "outputPath"),
                )
            "removeShadow" ->
                ShadowRemover.removeShadow(
                    requirePath(call, "inputPath"),
                    requirePath(call, "outputPath"),
                    call.argument<String>("filter") ?: "bright",
                )
            "fitPaper" ->
                PaperFit.fitPaper(
                    requirePath(call, "inputPath"),
                    requirePath(call, "outputPath"),
                )
            "rotate" ->
                Rotator.rotate(
                    requirePath(call, "inputPath"),
                    requirePath(call, "outputPath"),
                    (call.argument<Any>("quarterTurnsClockwise") as? Number)?.toInt() ?: 1,
                )
            "inkColorMask" -> {
                val colorDelta = requireDouble(call, "colorDelta", 0.05)
                WorkingSize.detect(appContext, requirePath(call, "inputPath"), requirePath(call, "maskPath")) { input, mask ->
                    InkColorMasker.mask(appContext, input, mask, colorDelta)
                }
            }
            "segmentationMask" -> {
                val threshold = requireDouble(call, "threshold", 0.5)
                val colorDelta = requireDouble(call, "colorDelta", 0.05)
                WorkingSize.detect(appContext, requirePath(call, "inputPath"), requirePath(call, "maskPath")) { input, mask ->
                    InkSegmenter.mask(appContext, input, mask, threshold, colorDelta)
                }
            }
            "applyMaskStrokes" ->
                MaskEditor.applyStrokes(
                    requirePath(call, "maskPath"),
                    requirePath(call, "outputPath"),
                    requireMapList(call, "strokes"),
                )
            "importImage" ->
                ImageImporter.import(
                    requirePath(call, "inputPath"),
                    requirePath(call, "outputPath"),
                )
            "renderPdf" ->
                PdfImporter.render(
                    requirePath(call, "inputPath"),
                    requirePath(call, "outputDir"),
                    requirePath(call, "prefix"),
                )
            "eraseWithMask" ->
                MaskEraser.erase(
                    requirePath(call, "inputPath"),
                    requirePath(call, "analysisPath"),
                    requirePath(call, "maskPath"),
                    requirePath(call, "outputPath"),
                )
            "eraseHandwriting" ->
                MultiPassEraser.erase(
                    appContext,
                    requirePath(call, "inputPath"),
                    requirePath(call, "analysisPath"),
                    requirePath(call, "maskPath"),
                    requirePath(call, "outputPath"),
                    call.argument<Boolean>("useModel") ?: true,
                    requireDouble(call, "threshold", 0.5),
                    requireDouble(call, "colorDelta", 0.05),
                )
            else -> throw ImageProcessingException("INVALID_ARGUMENT", "Unknown method: ${call.method}")
        }
    }

    private fun requirePath(call: MethodCall, key: String): String =
        call.argument<String>(key)
            ?: throw ImageProcessingException("INVALID_ARGUMENT", "Missing argument: $key")

    private fun requireDouble(call: MethodCall, key: String, default: Double): Double =
        (call.argument<Any>(key) as? Number)?.toDouble() ?: default

    @Suppress("UNCHECKED_CAST")
    private fun requireMapList(call: MethodCall, key: String): List<Map<String, Any>> =
        (call.argument<List<Any>>(key) ?: emptyList()) as List<Map<String, Any>>
}
