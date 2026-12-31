package com.example.analogclock

import android.content.Context
import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioTrack
import kotlin.math.PI
import kotlin.math.exp
import kotlin.math.sin

/**
 * 时钟音效播放器。
 *
 * - 走针声：assets/clock_tick.pcm、clock_tock.pcm，取自 CC0 公共领域的真实机械钟录音，
 *   44100Hz 单声道 16bit，已裁成 100ms 单次走针声（2ms 起振 + 约 30ms 机件余颤），
 *   嘀/嗒交替播放。
 * - 分钟提示音：代码实时合成的一声短促“滴”。
 * - 倒计时结束铃声：代码实时合成的两声“铛铛”。
 *
 * 音量分三级：主音量 × 各通道音量，最终交给 AudioTrack.setVolume 生效。
 */
class ClockSoundPlayer {

    private companion object {
        const val SAMPLE_RATE = 44100
    }

    private var tickTrack: AudioTrack? = null
    private var tockTrack: AudioTrack? = null
    private var beepTrack: AudioTrack? = null
    private var bellTrack: AudioTrack? = null

    /** 交替播放：true -> 嘀，false -> 嗒。 */
    private var playNextTick = true

    private var masterVolume = 0.8f
    private var tickVolume = 0.6f
    private var beepVolume = 0.8f

    fun prepare(context: Context) {
        tickTrack = createTrack(loadPcm(context, "clock_tick.pcm"))
        tockTrack = createTrack(loadPcm(context, "clock_tock.pcm"))
        beepTrack = createTrack(synthesizeMinuteBeep())
        bellTrack = createTrack(synthesizeBell())
        applyVolumes()
    }

    fun setMasterVolume(value: Float) {
        masterVolume = value
        applyVolumes()
    }

    fun setTickVolume(value: Float) {
        tickVolume = value
        applyVolumes()
    }

    fun setBeepVolume(value: Float) {
        beepVolume = value
        applyVolumes()
    }

    /** 走针声（每秒一次，嘀/嗒交替）。 */
    fun playTick() {
        val track = if (playNextTick) tickTrack else tockTrack
        playNextTick = !playNextTick
        replay(track)
    }

    /** 分钟提示音（分针每走一格响一声）。 */
    fun playMinuteBeep() {
        replay(beepTrack)
    }

    /** 倒计时结束铃声（铛铛两声）。 */
    fun playBell() {
        replay(bellTrack)
    }

    fun release() {
        tickTrack?.release()
        tockTrack?.release()
        beepTrack?.release()
        bellTrack?.release()
        tickTrack = null
        tockTrack = null
        beepTrack = null
        bellTrack = null
    }

    private fun applyVolumes() {
        tickTrack?.setVolume(masterVolume * tickVolume)
        tockTrack?.setVolume(masterVolume * tickVolume)
        beepTrack?.setVolume(masterVolume * beepVolume)
        bellTrack?.setVolume(masterVolume * beepVolume)
    }

    private fun replay(track: AudioTrack?) {
        if (track == null) return
        try {
            if (track.playState != AudioTrack.PLAYSTATE_STOPPED) {
                track.stop()
            }
            track.reloadStaticData()
            track.play()
        } catch (_: IllegalStateException) {
            // 音频设备异常时静默忽略，不影响走时
        }
    }

    /** 读取 assets 里的无头 16bit 单声道 PCM。 */
    private fun loadPcm(context: Context, name: String): ShortArray {
        context.assets.open(name).use { input ->
            val bytes = input.readBytes()
            val out = ShortArray(bytes.size / 2)
            for (i in out.indices) {
                val lo = bytes[i * 2].toInt() and 0xFF
                val hi = bytes[i * 2 + 1].toInt()
                out[i] = ((hi shl 8) or lo).toShort()
            }
            return out
        }
    }

    /** 合成分钟提示音：短促清脆的一声“滴”。 */
    private fun synthesizeMinuteBeep(): ShortArray {
        val count = SAMPLE_RATE * 200 / 1000
        val base = 1200.0
        val out = DoubleArray(count)
        for (i in 0 until count) {
            val t = i.toDouble() / SAMPLE_RATE
            val attack = if (t < 0.004) t / 0.004 else 1.0
            val decay = exp(-t * 26.0)
            val v = (sin(2 * PI * base * t) + 0.25 * sin(2 * PI * base * 2.0 * t)) * attack * decay
            out[i] = v
        }
        return toPcm(normalize(out), 0.75, fadeOutMs = 25)
    }

    /** 合成倒计时铃声：连敲两下的“铛、铛”，用多个泛音模拟金属钟声。 */
    private fun synthesizeBell(): ShortArray {
        val totalMs = 1500
        val count = SAMPLE_RATE * totalMs / 1000
        val out = DoubleArray(count)
        val strikeStarts = doubleArrayOf(0.0, 0.42)
        // 每行：泛音倍数、振幅、衰减系数
        val partials = arrayOf(
            doubleArrayOf(1.0, 1.0, 3.2),
            doubleArrayOf(2.0, 0.55, 4.6),
            doubleArrayOf(2.76, 0.35, 6.0),
            doubleArrayOf(5.4, 0.18, 9.0)
        )
        val baseFreq = 660.0
        for (strike in strikeStarts) {
            val start = (strike * SAMPLE_RATE).toInt()
            for (i in start until count) {
                val t = (i - start).toDouble() / SAMPLE_RATE
                val attack = if (t < 0.003) t / 0.003 else 1.0
                var v = 0.0
                for (p in partials) {
                    val f = baseFreq * p[0]
                    v += p[1] * sin(2 * PI * f * t) * exp(-t * p[2])
                }
                out[i] += v * attack
            }
        }
        return toPcm(normalize(out), 0.85, fadeOutMs = 60)
    }

    private fun normalize(data: DoubleArray): DoubleArray {
        var peak = 0.0
        for (v in data) {
            val a = if (v < 0) -v else v
            if (a > peak) peak = a
        }
        if (peak > 0.0) {
            val k = 1.0 / peak
            for (i in data.indices) data[i] *= k
        }
        return data
    }

    private fun toPcm(data: DoubleArray, amplitude: Double, fadeOutMs: Int): ShortArray {
        val fadeSamples = (SAMPLE_RATE * fadeOutMs / 1000).coerceAtMost(data.size)
        val fadeStart = data.size - fadeSamples
        val out = ShortArray(data.size)
        for (i in data.indices) {
            var v = data[i] * amplitude
            if (i >= fadeStart && fadeSamples > 0) {
                v *= (data.size - i).toDouble() / fadeSamples // 结尾淡出，避免“啪”的爆音
            }
            out[i] = (v.coerceIn(-1.0, 1.0) * Short.MAX_VALUE).toInt().toShort()
        }
        return out
    }

    private fun createTrack(samples: ShortArray): AudioTrack {
        val bufferSize = samples.size * 2 // 16bit 单声道
        val track = AudioTrack.Builder()
            .setAudioAttributes(
                AudioAttributes.Builder()
                    .setUsage(AudioAttributes.USAGE_MEDIA)
                    .setContentType(AudioAttributes.CONTENT_TYPE_SONIFICATION)
                    .build()
            )
            .setAudioFormat(
                AudioFormat.Builder()
                    .setEncoding(AudioFormat.ENCODING_PCM_16BIT)
                    .setSampleRate(SAMPLE_RATE)
                    .setChannelMask(AudioFormat.CHANNEL_OUT_MONO)
                    .build()
            )
            .setBufferSizeInBytes(bufferSize)
            .setTransferMode(AudioTrack.MODE_STATIC)
            .build()

        track.write(samples, 0, samples.size)
        return track
    }
}
