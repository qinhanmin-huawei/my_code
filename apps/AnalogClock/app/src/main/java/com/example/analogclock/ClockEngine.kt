package com.example.analogclock

import android.content.Context
import android.content.SharedPreferences
import android.os.Handler
import android.os.Looper
import android.os.PowerManager
import android.os.SystemClock
import java.util.Calendar

/**
 * 时钟核心：负责整秒走时、走针音效与倒计时。
 * 由前台服务驱动，切到其他 App 后仍继续运行；息屏时暂停。
 * 所有设置（音量、滴声开关、5 组倒计时预设、倒计时模式）都持久化到 SharedPreferences。
 */
object ClockEngine {

    interface Listener {
        fun onClockTick(calendar: Calendar)
        fun onCountdownChanged()
    }

    enum class CountdownState { IDLE, RUNNING, PAUSED, FINISHED }

    const val PRESET_COUNT = 5
    private val DEFAULT_PRESETS = intArrayOf(60, 180, 300, 600, 900)

    private const val PREFS_NAME = "clock_prefs"
    private const val KEY_MASTER = "master_volume"
    private const val KEY_TICK = "tick_volume"
    private const val KEY_CHIME = "chime_volume"
    private const val KEY_CHIME_ENABLED = "chime_enabled"
    private const val KEY_REPEAT = "countdown_repeat"
    private const val KEY_PRESET_PREFIX = "preset_"

    private var appContext: Context? = null
    private var prefs: SharedPreferences? = null
    private val soundPlayer = ClockSoundPlayer()
    private val handler = Handler(Looper.getMainLooper())

    private var listener: Listener? = null
    private var initialized = false
    private var running = false

    var screenOn = true
        private set

    var masterVolume = 80
        private set
    var tickVolume = 60
        private set
    var chimeVolume = 80
        private set
    var chimeEnabled = true
        private set
    var repeatEnabled = false
        private set

    val presets = IntArray(PRESET_COUNT)

    var selectedPreset = 0
        private set
    var countdownState = CountdownState.IDLE
        private set
    var remainingMs = 0L
        private set

    /** 倒计时运行的截止时刻（elapsedRealtime）。 */
    private var endAtElapsed = 0L

    /** 是否因息屏自动暂停，亮屏后自动恢复。 */
    private var autoPausedByScreen = false

    private var lastSecondIndex = Long.MIN_VALUE
    private var firstRefresh = true

    private val ticker = object : Runnable {
        override fun run() {
            val secondIndex = System.currentTimeMillis() / 1000L
            if (secondIndex != lastSecondIndex) {
                lastSecondIndex = secondIndex
                val calendar = Calendar.getInstance()
                listener?.onClockTick(calendar)

                if (!firstRefresh) {
                    soundPlayer.playTick()
                    if (chimeEnabled && calendar.get(Calendar.SECOND) == 0) {
                        soundPlayer.playMinuteBeep()
                    }
                }
                firstRefresh = false

                updateCountdown()
            }

            // 对齐到下一个整秒并留出安全余量
            val delay = 1000L - System.currentTimeMillis() % 1000L + 15L
            handler.postDelayed(this, delay)
        }
    }

    fun init(context: Context) {
        if (initialized) return
        val app = context.applicationContext
        appContext = app
        prefs = app.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
        loadSettings()
        soundPlayer.prepare(app)
        applyVolumes()
        selectedPreset = 0
        remainingMs = presets[0] * 1000L
        countdownState = CountdownState.IDLE
        autoPausedByScreen = false
        initialized = true
    }

    /** 由服务调用：开始后台走时（息屏状态下不会走）。 */
    fun start() {
        val ctx = appContext ?: return
        if (running) return
        val pm = ctx.getSystemService(Context.POWER_SERVICE) as PowerManager
        screenOn = pm.isInteractive
        running = true
        if (screenOn) startTicker()
    }

    /** 由服务销毁时调用：停止走时并释放音频资源。 */
    fun stop() {
        if (!initialized && !running) return
        handler.removeCallbacks(ticker)
        running = false
        initialized = false
        soundPlayer.release()
        appContext = null
        prefs = null
        listener = null
        countdownState = CountdownState.IDLE
        autoPausedByScreen = false
    }

    fun setListener(l: Listener?) {
        listener = l
    }

    private fun startTicker() {
        handler.removeCallbacks(ticker)
        lastSecondIndex = Long.MIN_VALUE
        firstRefresh = true
        handler.post(ticker)
    }

    /** 息屏 / 亮屏切换。 */
    fun setScreenOn(on: Boolean) {
        if (screenOn == on) return
        screenOn = on
        if (!running) return

        if (!on) {
            handler.removeCallbacks(ticker)
            if (countdownState == CountdownState.RUNNING) {
                remainingMs = (endAtElapsed - SystemClock.elapsedRealtime()).coerceAtLeast(0L)
                countdownState = CountdownState.PAUSED
                autoPausedByScreen = true
                notifyCountdown()
            }
        } else {
            if (autoPausedByScreen) {
                autoPausedByScreen = false
                if (countdownState == CountdownState.PAUSED && remainingMs > 0L) {
                    endAtElapsed = SystemClock.elapsedRealtime() + remainingMs
                    countdownState = CountdownState.RUNNING
                    notifyCountdown()
                }
            }
            startTicker()
        }
    }

    // ---------------- 设置 ----------------

    fun setMasterVolume(percent: Int) {
        masterVolume = percent.coerceIn(0, 100)
        prefs?.edit()?.putInt(KEY_MASTER, masterVolume)?.apply()
        applyVolumes()
    }

    fun setTickVolume(percent: Int) {
        tickVolume = percent.coerceIn(0, 100)
        prefs?.edit()?.putInt(KEY_TICK, tickVolume)?.apply()
        applyVolumes()
    }

    fun setChimeVolume(percent: Int) {
        chimeVolume = percent.coerceIn(0, 100)
        prefs?.edit()?.putInt(KEY_CHIME, chimeVolume)?.apply()
        applyVolumes()
    }

    fun setChimeEnabled(enabled: Boolean) {
        chimeEnabled = enabled
        prefs?.edit()?.putBoolean(KEY_CHIME_ENABLED, enabled)?.apply()
    }

    fun setCountdownRepeat(repeat: Boolean) {
        repeatEnabled = repeat
        prefs?.edit()?.putBoolean(KEY_REPEAT, repeat)?.apply()
    }

    fun setPresetDuration(index: Int, seconds: Int) {
        if (index !in 0 until PRESET_COUNT) return
        val sec = seconds.coerceIn(1, 99 * 3600 + 59 * 60 + 59)
        presets[index] = sec
        prefs?.edit()?.putInt(KEY_PRESET_PREFIX + index, sec)?.apply()
        if (index == selectedPreset && countdownState != CountdownState.RUNNING) {
            remainingMs = sec * 1000L
            countdownState = CountdownState.IDLE
            autoPausedByScreen = false
        }
        notifyCountdown()
    }

    // ---------------- 倒计时操作 ----------------

    fun selectPreset(index: Int) {
        if (index !in 0 until PRESET_COUNT) return
        selectedPreset = index
        remainingMs = presets[index] * 1000L
        countdownState = CountdownState.IDLE
        autoPausedByScreen = false
        notifyCountdown()
    }

    /** 开始 / 暂停 / 继续 / 重新开始。 */
    fun toggleCountdown() {
        when (countdownState) {
            CountdownState.IDLE, CountdownState.FINISHED -> {
                val duration = presets[selectedPreset] * 1000L
                if (duration <= 0L) return
                remainingMs = duration
                endAtElapsed = SystemClock.elapsedRealtime() + duration
                countdownState = CountdownState.RUNNING
            }
            CountdownState.RUNNING -> {
                remainingMs = (endAtElapsed - SystemClock.elapsedRealtime()).coerceAtLeast(0L)
                countdownState = CountdownState.PAUSED
            }
            CountdownState.PAUSED -> {
                if (remainingMs <= 0L) remainingMs = presets[selectedPreset] * 1000L
                endAtElapsed = SystemClock.elapsedRealtime() + remainingMs
                countdownState = CountdownState.RUNNING
            }
        }
        autoPausedByScreen = false
        notifyCountdown()
    }

    fun resetCountdown() {
        remainingMs = presets[selectedPreset] * 1000L
        countdownState = CountdownState.IDLE
        autoPausedByScreen = false
        notifyCountdown()
    }

    private fun updateCountdown() {
        if (countdownState != CountdownState.RUNNING) return
        val now = SystemClock.elapsedRealtime()
        val left = endAtElapsed - now
        if (left > 0L) {
            remainingMs = left
        } else {
            remainingMs = 0L
            soundPlayer.playBell()
            if (repeatEnabled) {
                val duration = presets[selectedPreset] * 1000L
                if (duration > 0L) {
                    endAtElapsed = now + duration
                    remainingMs = duration
                    countdownState = CountdownState.RUNNING
                } else {
                    countdownState = CountdownState.FINISHED
                }
            } else {
                countdownState = CountdownState.FINISHED
            }
        }
        notifyCountdown()
    }

    private fun notifyCountdown() {
        listener?.onCountdownChanged()
    }

    private fun applyVolumes() {
        soundPlayer.setMasterVolume(masterVolume / 100f)
        soundPlayer.setTickVolume(tickVolume / 100f)
        soundPlayer.setBeepVolume(chimeVolume / 100f)
    }

    private fun loadSettings() {
        val p = prefs ?: return
        masterVolume = p.getInt(KEY_MASTER, 80).coerceIn(0, 100)
        tickVolume = p.getInt(KEY_TICK, 60).coerceIn(0, 100)
        chimeVolume = p.getInt(KEY_CHIME, 80).coerceIn(0, 100)
        chimeEnabled = p.getBoolean(KEY_CHIME_ENABLED, true)
        repeatEnabled = p.getBoolean(KEY_REPEAT, false)
        for (i in 0 until PRESET_COUNT) {
            presets[i] = p.getInt(KEY_PRESET_PREFIX + i, DEFAULT_PRESETS[i]).coerceAtLeast(1)
        }
    }
}
