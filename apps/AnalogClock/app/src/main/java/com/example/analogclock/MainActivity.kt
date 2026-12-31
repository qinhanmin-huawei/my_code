package com.example.analogclock

import android.Manifest
import android.app.Activity
import android.content.Intent
import android.content.pm.PackageManager
import android.content.res.ColorStateList
import android.os.Build
import android.os.Bundle
import android.text.Editable
import android.text.InputFilter
import android.text.InputType
import android.text.TextWatcher
import android.view.Gravity
import android.view.View
import android.view.WindowManager
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.RadioButton
import android.widget.ScrollView
import android.widget.SeekBar
import android.widget.Switch
import android.widget.TextView
import java.util.Calendar
import java.util.Locale

class MainActivity : Activity(), ClockEngine.Listener {

    private lateinit var clockView: ClockView
    private lateinit var switchChime: Switch
    private lateinit var seekMaster: SeekBar
    private lateinit var seekTick: SeekBar
    private lateinit var seekChime: SeekBar
    private lateinit var labelMaster: TextView
    private lateinit var labelTick: TextView
    private lateinit var labelChime: TextView
    private lateinit var textCountdown: TextView
    private lateinit var textCountdownStatus: TextView
    private lateinit var presetRow: LinearLayout
    private lateinit var btnCountdownToggle: Button
    private lateinit var btnCountdownReset: Button
    private lateinit var btnSettingsToggle: Button
    private lateinit var settingsContainer: ScrollView
    private lateinit var radioRepeat: RadioButton
    private lateinit var radioStop: RadioButton
    private lateinit var presetEditContainer: LinearLayout

    private val presetButtons = mutableListOf<Button>()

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
        textCountdown = findViewById(R.id.textCountdown)
        textCountdownStatus = findViewById(R.id.textCountdownStatus)
        presetRow = findViewById(R.id.presetRow)
        btnCountdownToggle = findViewById(R.id.btnCountdownToggle)
        btnCountdownReset = findViewById(R.id.btnCountdownReset)
        btnSettingsToggle = findViewById(R.id.btnSettingsToggle)
        settingsContainer = findViewById(R.id.settingsContainer)
        radioRepeat = findViewById(R.id.radioRepeat)
        radioStop = findViewById(R.id.radioStop)
        presetEditContainer = findViewById(R.id.presetEditContainer)

        ClockEngine.init(applicationContext)
        startClockService()
        requestNotificationPermissionIfNeeded()

        setupCountdownViews()
        setupSettingsViews()
        refreshCountdownUi()
        refreshPresetButtons()
    }

    private fun startClockService() {
        startForegroundService(Intent(this, ClockService::class.java))
    }

    private fun requestNotificationPermissionIfNeeded() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU &&
            checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS) != PackageManager.PERMISSION_GRANTED
        ) {
            requestPermissions(arrayOf(Manifest.permission.POST_NOTIFICATIONS), 100)
        }
    }

    // ---------------- 倒计时界面 ----------------

    private fun setupCountdownViews() {
        for (i in 0 until ClockEngine.PRESET_COUNT) {
            val button = Button(this).apply {
                isAllCaps = false
                textSize = 12f
                minWidth = 0
                minimumWidth = 0
                setPadding(0, dp(8), 0, dp(8))
                setOnClickListener { ClockEngine.selectPreset(i) }
            }
            val params = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f)
            if (i > 0) params.marginStart = dp(4)
            presetRow.addView(button, params)
            presetButtons.add(button)
        }

        btnCountdownToggle.setOnClickListener { ClockEngine.toggleCountdown() }
        btnCountdownReset.setOnClickListener { ClockEngine.resetCountdown() }
    }

    private fun refreshCountdownUi() {
        val state = ClockEngine.countdownState
        val seconds = ((ClockEngine.remainingMs + 999L) / 1000L).toInt()
        textCountdown.text = formatDuration(seconds)

        val statusRes = when (state) {
            ClockEngine.CountdownState.IDLE -> R.string.countdown_idle
            ClockEngine.CountdownState.RUNNING -> R.string.countdown_running
            ClockEngine.CountdownState.PAUSED -> R.string.countdown_paused
            ClockEngine.CountdownState.FINISHED -> R.string.countdown_finished
        }
        textCountdownStatus.setText(statusRes)

        val toggleRes = when (state) {
            ClockEngine.CountdownState.IDLE -> R.string.countdown_start
            ClockEngine.CountdownState.RUNNING -> R.string.countdown_pause
            ClockEngine.CountdownState.PAUSED -> R.string.countdown_resume
            ClockEngine.CountdownState.FINISHED -> R.string.countdown_restart
        }
        btnCountdownToggle.setText(toggleRes)
    }

    private fun refreshPresetButtons() {
        for (i in presetButtons.indices) {
            val button = presetButtons[i]
            button.text = formatDuration(ClockEngine.presets[i])
            val selected = i == ClockEngine.selectedPreset
            button.backgroundTintList = ColorStateList.valueOf(
                getColor(if (selected) R.color.accent else R.color.button_bg)
            )
            button.setTextColor(getColor(if (selected) R.color.bg else R.color.text_primary))
        }
    }

    private fun formatDuration(totalSeconds: Int): String {
        val safe = totalSeconds.coerceAtLeast(0)
        val hours = safe / 3600
        val minutes = (safe % 3600) / 60
        val seconds = safe % 60
        return if (hours > 0) {
            String.format(Locale.US, "%d:%02d:%02d", hours, minutes, seconds)
        } else {
            String.format(Locale.US, "%02d:%02d", minutes, seconds)
        }
    }

    // ---------------- 设置界面（可收起） ----------------

    private fun setupSettingsViews() {
        btnSettingsToggle.setOnClickListener {
            val expand = settingsContainer.visibility != View.VISIBLE
            val lp = settingsContainer.layoutParams as LinearLayout.LayoutParams
            lp.height = 0
            lp.weight = if (expand) 1f else 0f
            settingsContainer.layoutParams = lp
            settingsContainer.visibility = if (expand) View.VISIBLE else View.GONE
            btnSettingsToggle.setText(if (expand) R.string.settings_collapse else R.string.settings_expand)
        }

        switchChime.isChecked = ClockEngine.chimeEnabled
        switchChime.setOnCheckedChangeListener { _, isChecked -> ClockEngine.setChimeEnabled(isChecked) }

        setupVolume(seekMaster, labelMaster, R.string.volume_master, ClockEngine.masterVolume) {
            ClockEngine.setMasterVolume(it)
        }
        setupVolume(seekTick, labelTick, R.string.volume_tick, ClockEngine.tickVolume) {
            ClockEngine.setTickVolume(it)
        }
        setupVolume(seekChime, labelChime, R.string.volume_chime, ClockEngine.chimeVolume) {
            ClockEngine.setChimeVolume(it)
        }

        if (ClockEngine.repeatEnabled) {
            radioRepeat.isChecked = true
        } else {
            radioStop.isChecked = true
        }
        radioRepeat.setOnCheckedChangeListener { _, checked ->
            if (checked) ClockEngine.setCountdownRepeat(true)
        }
        radioStop.setOnCheckedChangeListener { _, checked ->
            if (checked) ClockEngine.setCountdownRepeat(false)
        }

        buildPresetEditors()
    }

    private fun setupVolume(bar: SeekBar, label: TextView, labelRes: Int, initial: Int, onChanged: (Int) -> Unit) {
        fun render(progress: Int) {
            label.text = "${getString(labelRes)}  $progress%"
        }

        bar.progress = initial
        render(initial)
        bar.setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
            override fun onProgressChanged(seekBar: SeekBar?, progress: Int, fromUser: Boolean) {
                render(progress)
                onChanged(progress)
            }

            override fun onStartTrackingTouch(seekBar: SeekBar?) {}

            override fun onStopTrackingTouch(seekBar: SeekBar?) {}
        })
    }

    private fun buildPresetEditors() {
        for (i in 0 until ClockEngine.PRESET_COUNT) {
            val row = LinearLayout(this).apply {
                orientation = LinearLayout.HORIZONTAL
                gravity = Gravity.CENTER_VERTICAL
            }

            val label = TextView(this).apply {
                text = getString(R.string.preset_label, i + 1)
                textSize = 14f
                setTextColor(getColor(R.color.text_primary))
            }
            row.addView(label, LinearLayout.LayoutParams(dp(64), LinearLayout.LayoutParams.WRAP_CONTENT))

            val minEdit = createNumberEditor(3)
            row.addView(minEdit, LinearLayout.LayoutParams(dp(64), LinearLayout.LayoutParams.WRAP_CONTENT))
            row.addView(createUnitLabel(R.string.unit_minute))

            val secEdit = createNumberEditor(2)
            row.addView(secEdit, LinearLayout.LayoutParams(dp(56), LinearLayout.LayoutParams.WRAP_CONTENT))
            row.addView(createUnitLabel(R.string.unit_second))

            val presetSeconds = ClockEngine.presets[i]
            minEdit.setText((presetSeconds / 60).toString())
            secEdit.setText((presetSeconds % 60).toString())

            val watcher = object : TextWatcher {
                override fun beforeTextChanged(s: CharSequence?, start: Int, count: Int, after: Int) {}
                override fun onTextChanged(s: CharSequence?, start: Int, before: Int, count: Int) {}
                override fun afterTextChanged(s: Editable?) {
                    val minutes = minEdit.text.toString().toIntOrNull() ?: return
                    val seconds = secEdit.text.toString().toIntOrNull() ?: return
                    if (seconds > 59) return
                    val total = minutes * 60 + seconds
                    if (total <= 0) return
                    ClockEngine.setPresetDuration(i, total)
                }
            }
            minEdit.addTextChangedListener(watcher)
            secEdit.addTextChangedListener(watcher)

            val focusListener = View.OnFocusChangeListener { _, hasFocus ->
                if (!hasFocus) normalizePresetEditors(i, minEdit, secEdit)
            }
            minEdit.setOnFocusChangeListener(focusListener)
            secEdit.setOnFocusChangeListener(focusListener)

            presetEditContainer.addView(row)
        }
    }

    private fun createNumberEditor(maxLength: Int): EditText {
        return EditText(this).apply {
            inputType = InputType.TYPE_CLASS_NUMBER
            filters = arrayOf(InputFilter.LengthFilter(maxLength))
            gravity = Gravity.CENTER
            textSize = 14f
            setTextColor(getColor(R.color.text_primary))
            setSelection(text.length)
        }
    }

    private fun createUnitLabel(resId: Int): TextView {
        return TextView(this).apply {
            text = getString(resId)
            textSize = 14f
            setTextColor(getColor(R.color.text_secondary))
            setPadding(dp(2), 0, dp(8), 0)
        }
    }

    private fun normalizePresetEditors(index: Int, minEdit: EditText, secEdit: EditText) {
        val minutes = minEdit.text.toString().toIntOrNull() ?: 0
        val seconds = (secEdit.text.toString().toIntOrNull() ?: 0).coerceIn(0, 59)
        val total = minutes * 60 + seconds
        val fixedMinutes: Int
        val fixedSeconds: Int
        if (total <= 0) {
            fixedMinutes = 0
            fixedSeconds = 1
        } else {
            fixedMinutes = minutes
            fixedSeconds = seconds
        }
        minEdit.setText(fixedMinutes.toString())
        secEdit.setText(fixedSeconds.toString())
        ClockEngine.setPresetDuration(index, fixedMinutes * 60 + fixedSeconds)
    }

    // ---------------- 生命周期 ----------------

    override fun onResume() {
        super.onResume()
        ClockEngine.setListener(this)
        clockView.setTime(Calendar.getInstance())
        refreshCountdownUi()
        refreshPresetButtons()
    }

    override fun onPause() {
        super.onPause()
        ClockEngine.setListener(null)
    }

    override fun onDestroy() {
        super.onDestroy()
        ClockEngine.setListener(null)
        // 仅在用户主动关闭界面时停止后台服务；后台被系统回收界面时保持运行
        if (isFinishing) {
            stopService(Intent(this, ClockService::class.java))
        }
    }

    // ---------------- ClockEngine 回调 ----------------

    override fun onClockTick(calendar: Calendar) {
        clockView.setTime(calendar)
    }

    override fun onCountdownChanged() {
        refreshCountdownUi()
        refreshPresetButtons()
    }

    private fun dp(value: Int): Int = (value * resources.displayMetrics.density).toInt()
}
