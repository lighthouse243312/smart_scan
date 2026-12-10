package com.example.beacon_smart_scan.imageprocessing

import org.opencv.core.Mat
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Brings a cropped page to the exact A4 proportions (297 : 210) when it is close to them: a
 * scanner's or the page cropper's outline is a few percent off when the photo was taken at an
 * angle, and the page then looks squashed. The long side is kept, the short side resized. A page
 * further than [TOLERANCE] from A4 (a receipt, a card, a Letter sheet, a book spread) is copied
 * unchanged. Port: ios/Runner/PaperFit.hpp (keep the two in step).
 */
object PaperFit {
    private const val A4 = 297.0 / 210.0
    private const val TOLERANCE = 0.08   // relative difference of the aspect ratio from A4

    /** The page resized to A4, or null when it is not close enough to A4 (or already is). */
    fun fitA4(src: Mat): Mat? {
        val long = max(src.cols(), src.rows()); val short = min(src.cols(), src.rows())
        if (short <= 0) return null
        val ratio = long.toDouble() / short
        if (abs(ratio / A4 - 1.0) > TOLERANCE) return null
        val newShort = (long / A4).roundToInt()
        if (newShort == short) return null
        val size = if (src.cols() < src.rows()) Size(newShort.toDouble(), long.toDouble()) else Size(long.toDouble(), newShort.toDouble())
        val out = Mat()
        Imgproc.resize(src, out, size, 0.0, 0.0, if (newShort < short) Imgproc.INTER_AREA else Imgproc.INTER_CUBIC)
        return out
    }

    /** Returns the output path and "a4" (resized) or "kept" (copied unchanged). */
    fun fitPaper(inputPath: String, outputPath: String): Map<String, Any> {
        val src = ImageIO.readOrThrow(inputPath)
        try {
            val out = fitA4(src)
            try {
                ImageIO.writeOrThrow(out ?: src, outputPath)
            } finally {
                out?.release()
            }
            return mapOf("outputPath" to outputPath, "method" to if (out != null) "a4" else "kept")
        } finally {
            src.release()
        }
    }
}
