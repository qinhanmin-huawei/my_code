package com.example.analogclock

import android.app.Activity
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.view.WindowManager

class MainActivity : Activity() {

    private lateinit var clockView: ClockView
    private val soundPlayer = TickSoundPlayer()
    private val handler = Handler(Looper.getMainLooper())

    private var soundEnabled = true

    /** 首次进入时先不发声，从下一个整秒边界开始滴答。 */
    private var firstTick = true

    private val ticker = object : Runnable {
        override fun run() {
            clockView.refresh()

            if (!firstTick && soundEnabled) {
                soundPlayer.tick()
            }
            firstTick = false

            // 对齐到下一个整秒，避免长时间运行产生累计误差
            val now = System.currentTimeMillis()
            handler.postDelayed(this, 1000L - now % 1000L)
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        // 时钟常亮
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        setContentView(R.layout.activity_main)

        clockView = findViewById(R.id.clockView)

        soundPlayer.prepare()

        // 点击表盘：开关走针声
        clockView.setOnClickListener {
            soundEnabled = !soundEnabled
            clockView.setSoundOn(soundEnabled)
            if (!soundEnabled) {
                firstTick = true
            }
        }
    }

    override fun onResume() {
        super.onResume()
        firstTick = true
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
