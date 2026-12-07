package com.example.analogclock

import android.content.Context
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.Path
import android.graphics.RadialGradient
import android.graphics.Shader
import android.graphics.Typeface
import android.util.AttributeSet
import android.view.View
import java.util.Calendar
import java.util.Locale
import kotlin.math.cos
import kotlin.math.min
import kotlin.math.sin

/**
 * 仿真电子钟表盘：
 * - 圆形表盘 + 60 格刻度（整点刻度加粗加长）+ 1~12 数字
 * - 时针 / 分针（连续缓慢走动）与秒针（每秒跳动一格，石英钟效果）
 * - 表盘下方数字时间显示
 */
class ClockView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null,
    defStyleAttr: Int = 0
) : View(context, attrs, defStyleAttr) {

    private val facePaint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val glowPaint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val rimPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.STROKE }
    private val tickPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { strokeCap = Paint.Cap.ROUND }
    private val numeralPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        textAlign = Paint.Align.CENTER
        typeface = Typeface.create(Typeface.SERIF, Typeface.BOLD)
    }
    private val handPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
        strokeCap = Paint.Cap.ROUND
    }
    private val linePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { strokeCap = Paint.Cap.ROUND }
    private val digitalPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        textAlign = Paint.Align.CENTER
        typeface = Typeface.create(Typeface.MONOSPACE, Typeface.BOLD)
    }

    private val handPath = Path()

    private var calendar: Calendar = Calendar.getInstance()

    /** 走针声是否开启，仅用于表盘上的状态提示（变暗）。 */
    private var soundOn = true

    /** 由 Activity 每秒调用一次，刷新指针位置。 */
    fun refresh() {
        calendar = Calendar.getInstance()
        invalidate()
    }

    fun setSoundOn(on: Boolean) {
        if (soundOn != on) {
            soundOn = on
            invalidate()
        }
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)

        if (width == 0 || height == 0) return

        val cx = width / 2f
        val cy = height / 2f
        val radius = min(width, height) / 2f - dp(20f)
        if (radius <= 0f) return

        drawDialGlow(canvas, cx, cy, radius)
        drawDial(canvas, cx, cy, radius)
        drawTicks(canvas, cx, cy, radius)
        drawNumerals(canvas, cx, cy, radius)
        drawHands(canvas, cx, cy, radius)
        drawCenterCap(canvas, cx, cy, radius)
        drawDigitalTime(canvas, cx, cy, radius)
    }

    /** 表盘外围的柔和光晕，让钟面更有立体感。 */
    private fun drawDialGlow(canvas: Canvas, cx: Float, cy: Float, radius: Float) {
        glowPaint.shader = RadialGradient(
            cx, cy, radius * 1.3f,
            intArrayOf(0x3358A6FF, 0x0058A6FF),
            floatArrayOf(0.55f, 1f),
            Shader.TileMode.CLAMP
        )
        canvas.drawCircle(cx, cy, radius * 1.3f, glowPaint)
        glowPaint.shader = null
    }

    private fun drawDial(canvas: Canvas, cx: Float, cy: Float, radius: Float) {
        // 米白色表盘，带轻微球面渐变
        facePaint.shader = RadialGradient(
            cx, cy - radius * 0.28f, radius * 1.4f,
            intArrayOf(0xFFFEFCF7.toInt(), 0xFFE4DCCC.toInt()),
            null,
            Shader.TileMode.CLAMP
        )
        canvas.drawCircle(cx, cy, radius, facePaint)
        facePaint.shader = null

        // 外圈金属边框
        rimPaint.strokeWidth = radius * 0.055f
        rimPaint.color = 0xFF23262B.toInt()
        canvas.drawCircle(cx, cy, radius, rimPaint)

        rimPaint.strokeWidth = radius * 0.012f
        rimPaint.color = 0x66FFFFFF
        canvas.drawCircle(cx, cy, radius - radius * 0.04f, rimPaint)
    }

    private fun drawTicks(canvas: Canvas, cx: Float, cy: Float, radius: Float) {
        val outer = radius * 0.92f
        for (i in 0 until 60) {
            val isHourTick = i % 5 == 0
            val inner = if (isHourTick) radius * 0.815f else radius * 0.875f
            tickPaint.strokeWidth = if (isHourTick) radius * 0.022f else radius * 0.008f
            tickPaint.color = if (isHourTick) 0xFF1B1E24.toInt() else 0xFF8B9098.toInt()

            val angle = Math.toRadians(i * 6.0 - 90.0)
            val cosA = cos(angle).toFloat()
            val sinA = sin(angle).toFloat()
            canvas.drawLine(
                cx + cosA * inner, cy + sinA * inner,
                cx + cosA * outer, cy + sinA * outer,
                tickPaint
            )
        }
    }

    private fun drawNumerals(canvas: Canvas, cx: Float, cy: Float, radius: Float) {
        numeralPaint.textSize = radius * 0.15f
        numeralPaint.color = 0xFF1B1E24.toInt()
        val fm = numeralPaint.fontMetrics
        val vOffset = -(fm.ascent + fm.descent) / 2f
        val numberRadius = radius * 0.70f

        for (n in 1..12) {
            val angle = Math.toRadians(n * 30.0 - 90.0)
            val x = cx + (cos(angle) * numberRadius).toFloat()
            val y = cy + (sin(angle) * numberRadius).toFloat() + vOffset
            canvas.drawText(n.toString(), x, y, numeralPaint)
        }
    }

    private fun drawHands(canvas: Canvas, cx: Float, cy: Float, radius: Float) {
        val hour = calendar.get(Calendar.HOUR_OF_DAY)
        val minute = calendar.get(Calendar.MINUTE)
        val second = calendar.get(Calendar.SECOND)

        // 石英钟：秒针每秒跳一格
        val secondAngle = second * 6f
        // 分针/时针平滑走动
        val minuteAngle = minute * 6f + second * 0.1f
        val hourAngle = (hour % 12) * 30f + minute * 0.5f

        val handColor = 0xFF1B1E24.toInt()

        drawTaperedHand(canvas, cx, cy, hourAngle, radius * 0.50f, radius * 0.030f, radius * 0.070f, handColor)
        drawTaperedHand(canvas, cx, cy, minuteAngle, radius * 0.72f, radius * 0.022f, radius * 0.070f, handColor)

        // 秒针：细长红线 + 尾部配重
        canvas.save()
        canvas.rotate(secondAngle, cx, cy)
        linePaint.style = Paint.Style.STROKE
        linePaint.color = 0xFFE53935.toInt()
        linePaint.strokeWidth = radius * 0.012f
        canvas.drawLine(cx, cy + radius * 0.17f, cx, cy - radius * 0.84f, linePaint)

        handPaint.style = Paint.Style.FILL
        handPaint.color = 0xFFE53935.toInt()
        canvas.drawCircle(cx, cy + radius * 0.17f, radius * 0.030f, handPaint)
        canvas.restore()
    }

    /** 绘制锥形指针：从尾部 anchor 到针尖。 */
    private fun drawTaperedHand(
        canvas: Canvas,
        cx: Float,
        cy: Float,
        angle: Float,
        length: Float,
        halfWidth: Float,
        tail: Float,
        color: Int
    ) {
        canvas.save()
        canvas.rotate(angle, cx, cy)

        handPath.reset()
        handPath.moveTo(cx - halfWidth, cy + tail)
        handPath.lineTo(cx, cy - length)
        handPath.lineTo(cx + halfWidth, cy + tail)
        handPath.close()

        handPaint.style = Paint.Style.FILL
        handPaint.color = color
        canvas.drawPath(handPath, handPaint)
        // 圆润的尾部
        canvas.drawCircle(cx, cy + tail, halfWidth, handPaint)

        canvas.restore()
    }

    private fun drawCenterCap(canvas: Canvas, cx: Float, cy: Float, radius: Float) {
        handPaint.style = Paint.Style.FILL
        handPaint.color = 0xFF1B1E24.toInt()
        canvas.drawCircle(cx, cy, radius * 0.036f, handPaint)

        handPaint.color = 0xFFE53935.toInt()
        canvas.drawCircle(cx, cy, radius * 0.017f, handPaint)
    }

    private fun drawDigitalTime(canvas: Canvas, cx: Float, cy: Float, radius: Float) {
        val hour = calendar.get(Calendar.HOUR_OF_DAY)
        val minute = calendar.get(Calendar.MINUTE)
        val second = calendar.get(Calendar.SECOND)
        val text = String.format(Locale.US, "%02d:%02d:%02d", hour, minute, second)

        digitalPaint.textSize = radius * 0.125f
        digitalPaint.color = 0xFF3A4048.toInt()
        // 静音时把数字时间调暗，作为状态提示
        digitalPaint.alpha = if (soundOn) 255 else 110

        val fm = digitalPaint.fontMetrics
        val vOffset = -(fm.ascent + fm.descent) / 2f
        canvas.drawText(text, cx, cy + radius * 0.42f + vOffset, digitalPaint)
    }

    private fun dp(value: Float): Float = value * resources.displayMetrics.density
}
