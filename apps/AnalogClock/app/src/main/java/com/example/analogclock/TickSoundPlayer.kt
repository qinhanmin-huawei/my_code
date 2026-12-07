package com.example.analogclock

import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioTrack
import kotlin.math.PI
import kotlin.math.exp
import kotlin.math.sin
import kotlin.random.Random

/**
 * 仿真走针声播放器。
 *
 * 不依赖任何音频素材文件：启动时用代码合成两段短促的“滴/答”脉冲波形，
 * 写入 MODE_STATIC 的 AudioTrack，每秒交替播放一次，模拟机械钟摆的走时声。
 */
class TickSoundPlayer {

    private companion object {
        const val SAMPLE_RATE = 44100
    }

    private var tickTrack: AudioTrack? = null
    private var tockTrack: AudioTrack? = null

    /** 交替播放：true -> 滴，false -> 答。 */
    private var playNextTick = true

    fun prepare() {
        // 滴：频率偏高、衰减快、带一点噪声，听感更清脆
        tickTrack = createTrack(synthesize(2800.0, 42, 95.0, 0.30))
        // 答：频率偏低、稍长，形成“滴-答”节奏
        tockTrack = createTrack(synthesize(2000.0, 52, 80.0, 0.30))
    }

    /** 播放一次走针声。 */
    fun tick() {
        val track = if (playNextTick) tickTrack else tockTrack
        playNextTick = !playNextTick
        replay(track)
    }

    fun release() {
        tickTrack?.release()
        tockTrack?.release()
        tickTrack = null
        tockTrack = null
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
            // 设备音频异常时静默忽略，不影响时钟走时
        }
    }

    /**
     * 合成一段短促的敲击声。
     *
     * @param freq     主频（Hz），越高越“滴”，越低越“答”
     * @param duration 时长（ms）
     * @param decay    指数衰减系数，越大衰减越快、声音越短促
     * @param noiseAmt 噪声占比，模拟机械敲击的沙沙感
     */
    private fun synthesize(freq: Double, duration: Int, decay: Double, noiseAmt: Double): ShortArray {
        val count = SAMPLE_RATE * duration / 1000
        val out = ShortArray(count)
        for (i in 0 until count) {
            val t = i.toDouble() / SAMPLE_RATE
            val envelope = exp(-decay * t)
            // 基频 + 二次谐波，音色更接近真实敲击
            val tone = sin(2.0 * PI * freq * t) * 0.72 +
                sin(2.0 * PI * freq * 2.0 * t) * 0.28
            val noise = (Random.nextDouble() * 2.0 - 1.0) * noiseAmt
            val value = (tone + noise) * envelope * 0.6
            out[i] = (value.coerceIn(-1.0, 1.0) * Short.MAX_VALUE).toInt().toShort()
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
