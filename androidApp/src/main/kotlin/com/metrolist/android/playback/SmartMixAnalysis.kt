package com.metrolist.android.playback

import android.content.Context
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.floor
import kotlin.math.ln
import kotlin.math.log2
import kotlin.math.pow
import kotlin.math.roundToInt
import kotlin.math.roundToLong
import kotlin.math.sin
import kotlin.math.sqrt

internal data class SmartMixProfile(
    val bpm: Double,
    val beatOffsetMs: Double?,
    val key: Int?,
) {
    val beatMs: Double get() = 60_000.0 / bpm
}

internal fun smartMixTempoRatio(
    outgoing: SmartMixProfile,
    incoming: SmartMixProfile,
): Double = listOf(0.5, 1.0, 2.0).map { outgoing.bpm / (incoming.bpm * it) }.minBy { abs(ln(it)) }

internal fun smartMixPlan(
    outgoing: SmartMixProfile,
    incoming: SmartMixProfile,
    maxTempoPercent: Float,
    matchKey: Boolean,
    matchBeat: Boolean,
    bars: Int,
    configuredDurationMs: Long,
    outgoingDurationMs: Long,
    incomingDurationMs: Long,
    speed: Float,
    pitch: Float,
): SmartMixTransition? {
    if (!maxTempoPercent.isFinite() || speed <= 0f || pitch <= 0f) return null
    val ratio = smartMixTempoRatio(outgoing, incoming)
    if (abs(ratio - 1.0) > maxTempoPercent / 100.0) return null
    val semitones = if (matchKey) harmonicShift(outgoing.key, incoming.key) else 0
    val period = outgoing.beatMs
    if (!period.isFinite() || period <= 0.0 || !ratio.isFinite() || ratio <= 0.0) return null

    // The analyzer estimates beat phase, not meter or downbeats. Assume four beats per bar.
    val barMs = period * 4
    val phase =
        if (matchBeat && outgoing.beatOffsetMs != null && incoming.beatOffsetMs != null) {
            outgoing.beatOffsetMs - incoming.beatOffsetMs / ratio
        } else {
            null
        }
    // Leave room to align to an earlier beat and retain at least one second of each track.
    val alignmentMargin = if (phase != null) period else 0.0
    val maximumFadeMs =
        minOf(
            outgoingDurationMs - 1_000.0 - alignmentMargin,
            incomingDurationMs / ratio - 1_000.0,
        )
    val durationMs =
        if (matchBeat) {
            val availableBars = (maximumFadeMs / barMs).toInt()
            val transitionBars = minOf(bars.coerceIn(1, 16), availableBars)
            if (transitionBars < 1) return null
            (transitionBars * barMs).roundToLong()
        } else {
            val timed = minOf(configuredDurationMs.toDouble(), maximumFadeMs)
            if (timed < 1_000.0) return null
            timed.roundToLong()
        }
    val latestStart = outgoingDurationMs - durationMs - 250L
    val startPositionMs =
        if (phase != null) {
            (phase + floor((latestStart - phase) / period) * period).roundToLong()
        } else {
            latestStart
        }
    return SmartMixTransition(
        startPositionMs = startPositionMs.coerceAtLeast(0L),
        durationMs = durationMs,
        speed = speed * ratio.toFloat(),
        pitch = pitch * 2.0.pow(semitones / 12.0).toFloat(),
    )
}

// Keys 0..11 are major, 12..23 are minor. Prefer no transposition over shifting a compatible key.
private fun harmonicShift(
    outgoing: Int?,
    incoming: Int?,
): Int {
    if (outgoing == null || incoming == null) return 0

    fun compatible(key: Int): Boolean {
        val root = key % 12
        val target = outgoing % 12
        val distance = (root - target + 12) % 12
        val sameMode = key / 12 == outgoing / 12
        return if (sameMode) {
            distance == 0 || distance == 5 || distance == 7
        } else {
            distance == if (outgoing < 12) 9 else 3
        }
    }
    return listOf(0, 1, -1, 2, -2).firstOrNull { shift ->
        compatible(incoming / 12 * 12 + (incoming % 12 + shift + 12) % 12)
    } ?: 0
}

/** Versioned, bounded cache of derived audio features, never PCM. */
internal class SmartMixLibrary(
    context: Context,
) {
    private val preferences = context.getSharedPreferences("smart_mix_profiles_v1", Context.MODE_PRIVATE)
    private val profiles = LinkedHashMap<String, SmartMixProfile>(16, 0.75f, true)
    private val attempted = mutableSetOf<String>()

    init {
        preferences.all.forEach { (id, value) ->
            val parts = (value as? String)?.split(',') ?: return@forEach
            if (parts.size != 3) return@forEach
            val bpm = parts[0].toDoubleOrNull()?.takeIf { it in 60.0..180.0 } ?: return@forEach
            val phase = parts[1].toDoubleOrNull()?.takeIf { it.isFinite() && it >= 0.0 && it < 60_000.0 / bpm }
            val key = parts[2].toIntOrNull()?.takeIf { it in 0..23 }
            profiles[id] = SmartMixProfile(bpm, phase, key)
        }
    }

    @Synchronized
    fun profile(id: String?): SmartMixProfile? = id?.let { profiles[it] }

    @Synchronized
    fun shouldAnalyze(id: String): Boolean = id !in profiles && id !in attempted

    @Synchronized
    fun beginAnalysis(id: String): Boolean {
        if (!shouldAnalyze(id)) return false
        if (attempted.size >= MAX_PROFILES) attempted.clear()
        return attempted.add(id)
    }

    @Synchronized
    fun remember(
        id: String,
        profile: SmartMixProfile,
    ) {
        profiles[id] = profile
        val editor =
            preferences.edit().putString(
                id,
                "${profile.bpm},${profile.beatOffsetMs ?: ""},${profile.key ?: ""}",
            )
        while (profiles.size > MAX_PROFILES) {
            val oldest = profiles.keys.first()
            profiles.remove(oldest)
            editor.remove(oldest)
        }
        editor.apply()
    }

    companion object {
        private const val MAX_PROFILES = 2_000
    }
}

/** Offline DSP on a short, downsampled excerpt. No model or network request is needed. */
internal object SmartMixAnalysis {
    const val SAMPLE_RATE = 8_000
    const val SAMPLE_COUNT = SAMPLE_RATE * 32
    private const val FFT_SIZE = 2_048
    private const val HOP = 128
    private const val MIN_BPM = 60
    private const val MAX_BPM = 180
    private const val FRAME_MS = HOP * 1_000.0 / SAMPLE_RATE

    fun analyze(
        samples: FloatArray,
        offsetMs: Double,
    ): SmartMixProfile? {
        if (samples.size < SAMPLE_COUNT) return null
        val frameCount = (samples.size - FFT_SIZE) / HOP + 1
        val flux = DoubleArray(frameCount)
        val chroma = DoubleArray(12)
        val previous = DoubleArray(FFT_SIZE / 2)
        val real = DoubleArray(FFT_SIZE)
        val imaginary = DoubleArray(FFT_SIZE)
        val window = DoubleArray(FFT_SIZE) { 0.5 - 0.5 * cos(2.0 * PI * it / (FFT_SIZE - 1)) }
        val magnitudes = DoubleArray(FFT_SIZE / 2)
        for (frame in 0 until frameCount) {
            val start = frame * HOP
            for (i in real.indices) {
                real[i] = samples[start + i] * window[i]
                imaginary[i] = 0.0
            }
            fft(real, imaginary)
            for (bin in 1 until previous.size) {
                val magnitude = sqrt(real[bin] * real[bin] + imaginary[bin] * imaginary[bin])
                magnitudes[bin] = magnitude
                val compressed = ln(1.0 + magnitude)
                if (frame > 0 && bin < 800) flux[frame] += (compressed - previous[bin]).coerceAtLeast(0.0)
                previous[bin] = compressed
            }
            if (frame % 8 == 0) {
                for (bin in 28 until 512) {
                    val center = magnitudes[bin]
                    val left = magnitudes[bin - 1]
                    val right = magnitudes[bin + 1]
                    if (center <= left || center <= right || center < 0.01) continue
                    val curvature = left - 2.0 * center + right
                    val fine = if (curvature == 0.0) 0.0 else (0.5 * (left - right) / curvature).coerceIn(-0.5, 0.5)
                    val frequency = (bin + fine) * SAMPLE_RATE / FFT_SIZE
                    val note = (69.0 + 12.0 * log2(frequency / 440.0)).roundToInt()
                    chroma[(note % 12 + 12) % 12] += sqrt(center)
                }
            }
        }
        val mean = flux.average()
        if (mean <= 0.01) return null
        val onsets = DoubleArray(frameCount) { (flux[it] - mean).coerceAtLeast(0.0) }
        val minLag = (60_000.0 / MAX_BPM / FRAME_MS).toInt()
        val maxLag = (60_000.0 / MIN_BPM / FRAME_MS).roundToInt()

        fun correlation(lag: Int): Double {
            var dot = 0.0
            var leftEnergy = 0.0
            var rightEnergy = 0.0
            for (i in lag until onsets.size) {
                val a = onsets[i]
                val b = onsets[i - lag]
                dot += a * b
                leftEnergy += a * a
                rightEnergy += b * b
            }
            return if (leftEnergy > 0.0 && rightEnergy > 0.0) dot / sqrt(leftEnergy * rightEnergy) else 0.0
        }
        val scores = DoubleArray(maxLag * 2 + 2) { if (it > 0) correlation(it) else 0.0 }
        val best =
            (minLag..maxLag)
                .filter { scores[it] >= scores[it - 1] && scores[it] >= scores[it + 1] }
                .maxByOrNull { scores[it] + 0.3 * scores[it * 2] } ?: return null
        if (scores[best] < 0.24) return null
        val curvature = scores[best - 1] - 2.0 * scores[best] + scores[best + 1]
        val fine = if (curvature == 0.0) 0.0 else (0.5 * (scores[best - 1] - scores[best + 1]) / curvature).coerceIn(-0.5, 0.5)
        val period = (best + fine) * FRAME_MS
        val bpm = 60_000.0 / period
        if (bpm !in MIN_BPM.toDouble()..MAX_BPM.toDouble()) return null
        var x = 0.0
        var y = 0.0
        var weight = 0.0
        for (i in onsets.indices) {
            val phase = 2 * PI * (offsetMs + i * FRAME_MS + FFT_SIZE * 500.0 / SAMPLE_RATE) / period
            x += onsets[i] * cos(phase)
            y += onsets[i] * sin(phase)
            weight += onsets[i]
        }
        val beatOffset =
            if (weight > 0 && sqrt(x * x + y * y) / weight >= 0.32) {
                val phase = atan2(y, x) * period / (2 * PI)
                (phase % period + period) % period
            } else {
                null
            }
        return SmartMixProfile(bpm, beatOffset, estimateKey(chroma))
    }

    private fun estimateKey(chroma: DoubleArray): Int? {
        if (chroma.sum() <= 0.0) return null
        // Major/minor tonal profiles, correlated against all twelve rotations.
        val major = doubleArrayOf(6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88)
        val minor = doubleArrayOf(6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17)
        val mean = chroma.average()
        val scores =
            (0..23)
                .map { key ->
                    val template = if (key < 12) major else minor
                    val templateMean = template.average()
                    var dot = 0.0
                    var a = 0.0
                    var b = 0.0
                    for (i in 0 until 12) {
                        val p = chroma[(i + key % 12) % 12] - mean
                        val q = template[i] - templateMean
                        dot += p * q
                        a += p * p
                        b += q * q
                    }
                    key to if (a > 0 && b > 0) dot / sqrt(a * b) else 0.0
                }.sortedByDescending { it.second }
        val best = scores[0]
        return best.first.takeIf { best.second >= 0.6 && best.second - scores[1].second >= 0.08 }
    }

    private fun fft(
        real: DoubleArray,
        imaginary: DoubleArray,
    ) {
        var j = 0
        for (i in 1 until real.size) {
            var bit = real.size shr 1
            while ((j and bit) != 0) {
                j = j xor bit
                bit = bit shr 1
            }
            j = j xor bit
            if (i < j) {
                val value = real[i]
                real[i] = real[j]
                real[j] = value
            }
        }
        var length = 2
        while (length <= real.size) {
            val angle = -2.0 * PI / length
            val stepReal = cos(angle)
            val stepImaginary = sin(angle)
            for (start in real.indices step length) {
                var wr = 1.0
                var wi = 0.0
                for (index in start until start + length / 2) {
                    val other = index + length / 2
                    val r = real[other] * wr - imaginary[other] * wi
                    val im = real[other] * wi + imaginary[other] * wr
                    real[other] = real[index] - r
                    imaginary[other] = imaginary[index] - im
                    real[index] += r
                    imaginary[index] += im
                    val next = wr * stepReal - wi * stepImaginary
                    wi = wr * stepImaginary + wi * stepReal
                    wr = next
                }
            }
            length *= 2
        }
    }
}
