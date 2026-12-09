package com.example.analogclock

import android.app.Activity
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.view.WindowManager
import android.widget.SeekBar
import android.widget.Switch
import android.widget.TextView
import java.util.Calendar

class MainActivity : Activity() {

    private lateinit var clockView: ClockView
    private lateinit var switchChime: Switch
    private lateinit var seekMaster: SeekBar
    private lateinit var seekTick: SeekBar
    private lateinit var seekChime: SeekBar
    private lateinit var labelMaster: TextView
    private lateinit var labelTick: TextView
    private lateinit var labelChime: TextView

    private val soundPlayer = ClockSoundPlayer()
    private val handler = Handler(Looper.getMainLooper())

    /** 已处理的整秒序号，只有它变化时才刷新指针，避免重复刷新导致的跳格。 */
    private var lastSecondIndex = Long.MIN_VALUE

    /** 进入界面后的第一次刷新只对时，不发声。 */
    private var firstRefresh = true

    private val ticker = object : Runnable {
        override fun run() {
            val secondIndex = System.currentTimeMillis() / 1000L

            if (secondIndex != lastSecondIndex) {
                lastSecondIndex = secondIndex
                val calendar = Calendar.getInstance()
                clockView.setTime(calendar)

                if (!firstRefresh) {
                    soundPlayer.playTick()
                    // 秒针转满一圈（秒回到 0）时，分针走一格，提示一声
                    if (switchChime.isChecked && calendar.get(Calendar.SECOND) == 0) {
                        soundPlayer.playMinuteBeep()
                    }
                }
                firstRefresh = false
            }

            // 对齐到下一个整秒并留出安全余量，保证回调总落在整秒之后，
            // 避免"停一拍再跳两格"的抖动
            val delay = 1000L - System.currentTimeMillis() % 1000L + 15L
            handler.postDelayed(this, delay)
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        // 时钟常亮
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        setContentView(R.layout.activity_main)

        clockView = findViewById(R.id.clockView)
        switchChime = findViewById(R.id.switchChime)
        seekMaster = findViewById(R.id.seekMaster)
        seekTick = findViewById(R.id.seekTick)
        seekChime = findViewById(R.id.seekChime)
        labelMaster = findViewById(R.id.labelMaster)
        labelTick = findViewById(R.id.labelTick)
        labelChime = findViewById(R.id.labelChime)

        soundPlayer.prepare(this)

        setupVolume(seekMaster, labelMaster, R.string.volume_master) { soundPlayer.setMasterVolume(it) }
        setupVolume(seekTick, labelTick, R.string.volume_tick) { soundPlayer.setTickVolume(it) }
        setupVolume(seekChime, labelChime, R.string.volume_chime) { soundPlayer.setBeepVolume(it) }
    }

    /** 绑定一个音量滑杆：同步标签文字与实际音量。 */
    private fun setupVolume(bar: SeekBar, label: TextView, labelRes: Int, onChanged: (Float) -> Unit) {
        fun render(progress: Int) {
            label.text = "${getString(labelRes)}  $progress%"
        }

        bar.setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
            override fun onProgressChanged(seekBar: SeekBar?, progress: Int, fromUser: Boolean) {
                render(progress)
                onChanged(progress / 100f)
            }

            override fun onStartTrackingTouch(seekBar: SeekBar?) {}

            override fun onStopTrackingTouch(seekBar: SeekBar?) {}
        })

        // 应用初始值
        render(bar.progress)
        onChanged(bar.progress / 100f)
    }

    override fun onResume() {
        super.onResume()
        lastSecondIndex = Long.MIN_VALUE
        firstRefresh = true
        handler.post(ticker)
    }

    override fun onPause() {
        super.onPause()
        handler.removeCallbacks(ticker)
    }

    override fun onDestroy() {
        super.onDestroy()
        handler.removeCallbacks(ticker)
        soundPlayer.release()
    }
}
