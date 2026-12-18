package com.metrolist.android.playback

import androidx.media3.common.C
import androidx.media3.common.Timeline
import androidx.media3.common.audio.AudioProcessor
import androidx.media3.common.audio.BaseAudioProcessor
import com.metrolist.shared.youtube.playback.PlaybackResource
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import java.nio.ByteBuffer
import java.nio.ByteOrder

/** Observe decoded PCM without modifying the audio or doing FFT work on the playback thread. */
internal class SmartMixAudioProcessor(
    private val library: SmartMixLibrary,
    private val scope: CoroutineScope,
) : BaseAudioProcessor() {
    @Volatile var enabled = false
    private var songId: String? = null
    private var excerpt: FloatArray? = null
    private var count = 0
    private var captured = false
    private var offsetMs = 0.0
    private var framesSeen = 0L
    private var phase = 0
    private var sum = 0.0
    private var samplesInGroup = 0
    private var pendingInput = AudioProcessor.EMPTY_BUFFER
    private var pendingOutput = AudioProcessor.EMPTY_BUFFER
    private val passthrough = PassthroughView()

    override fun onConfigure(inputAudioFormat: AudioProcessor.AudioFormat): AudioProcessor.AudioFormat =
        if (inputAudioFormat.encoding == C.ENCODING_PCM_16BIT && inputAudioFormat.sampleRate >= SmartMixAnalysis.SAMPLE_RATE) {
            inputAudioFormat
        } else {
            AudioProcessor.AudioFormat.NOT_SET
        }

    override fun onFlush(streamMetadata: AudioProcessor.StreamMetadata) {
        pendingInput = AudioProcessor.EMPTY_BUFFER
        pendingOutput = AudioProcessor.EMPTY_BUFFER
        val resource =
            streamMetadata.periodUid?.takeUnless { streamMetadata.timeline.isEmpty }?.let { uid ->
                val timeline = streamMetadata.timeline
                val window = timeline.getWindow(timeline.getPeriodByUid(uid, Timeline.Period()).windowIndex, Timeline.Window())
                window.mediaItem.localConfiguration?.tag as? PlaybackResource
            }
        songId = resource?.takeUnless { it.isLive || it.hasVideo }?.videoId
        offsetMs = streamMetadata.positionOffsetUs / 1_000.0
        framesSeen = 0
        captured = false
        resetCapture()
    }

    override fun queueInput(inputBuffer: ByteBuffer) {
        if (pendingOutput.hasRemaining()) return
        pendingInput.position(pendingInput.limit())
        pendingInput = AudioProcessor.EMPTY_BUFFER
        pendingOutput = AudioProcessor.EMPTY_BUFFER
        if (!inputBuffer.hasRemaining()) return
        val frames = inputBuffer.remaining() / inputAudioFormat.bytesPerFrame
        if (enabled && !captured) {
            val id = songId
            if (id != null && library.shouldAnalyze(id)) {
                if (excerpt == null) {
                    excerpt = FloatArray(SmartMixAnalysis.SAMPLE_COUNT)
                    count = 0
                    // A processor can be enabled after a stream already started.
                    captureOffsetMs = offsetMs + framesSeen * 1_000.0 / inputAudioFormat.sampleRate
                }
                fillExcerpt(inputBuffer, id)
            } else {
                resetCapture()
                captured = true
            }
        } else if (!enabled && excerpt != null) {
            resetCapture()
        }
        framesSeen += frames
        pendingInput = inputBuffer
        pendingOutput = passthrough.of(inputBuffer)
    }

    private var captureOffsetMs = 0.0

    private fun fillExcerpt(
        inputBuffer: ByteBuffer,
        id: String,
    ) {
        val data = excerpt ?: return
        val buffer = inputBuffer.duplicate().order(ByteOrder.LITTLE_ENDIAN)
        val channels = inputAudioFormat.channelCount
        val rate = inputAudioFormat.sampleRate
        while (buffer.remaining() >= inputAudioFormat.bytesPerFrame && count < data.size) {
            var mixed = 0
            repeat(channels) { mixed += buffer.short.toInt() }
            sum += mixed / (32_768.0 * channels)
            samplesInGroup++
            phase += SmartMixAnalysis.SAMPLE_RATE
            if (phase >= rate) {
                phase -= rate
                data[count++] = (sum / samplesInGroup).toFloat()
                sum = 0.0
                samplesInGroup = 0
            }
        }
        if (count == data.size) {
            captured = true
            val start = captureOffsetMs
            resetCapture()
            if (library.beginAnalysis(id)) {
                scope.launch(Dispatchers.Default) {
                    SmartMixAnalysis.analyze(data, start)?.let { library.remember(id, it) }
                }
            }
        }
    }

    private fun resetCapture() {
        excerpt = null
        count = 0
        phase = 0
        sum = 0.0
        samplesInGroup = 0
    }

    override fun getOutput(): ByteBuffer {
        super.getOutput()
        return pendingOutput
    }

    override fun isEnded(): Boolean = super.isEnded() && !pendingOutput.hasRemaining()

    override fun onReset() {
        pendingInput = AudioProcessor.EMPTY_BUFFER
        pendingOutput = AudioProcessor.EMPTY_BUFFER
        passthrough.reset()
        songId = null
        resetCapture()
    }
}
