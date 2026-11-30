"""Целевая функция: усреднённая по гамма-циклу частота E ≈ произведению.

Readout — скользящее среднее частоты E по окну ~один гамма-цикл (извлекает
огибающую), сравнивается с целевой огибающей-произведением на стационарных
участках (mask). Возвращает скалярный masked-MSE; дифференцируема (GradientTape).
"""

import tensorflow as tf


def moving_average(x, window):
    """Скользящее среднее по времени, окно window шагов (центрированное).

    x: [batch, T, channels]. Возвращает ту же форму. Реализовано depthwise
    conv1d с равномерным ядром (градиент conv1d точный; avg_pool1d давал
    систематическую ошибку градиента ~0.3%, см. checks/check_gradient_fd.py).
    """
    if window <= 1:
        return x
    dtype = x.dtype
    b = tf.shape(x)[0]
    n = tf.shape(x)[1]
    c = tf.shape(x)[2]
    kernel = tf.ones([window, 1, 1], dtype=dtype) / tf.cast(window, dtype)
    x_t = tf.transpose(x, [0, 2, 1])          # [B, C, T]
    x_t = tf.reshape(x_t, [b * c, n, 1])      # [B*C, T, 1]
    y = tf.nn.conv1d(x_t, kernel, stride=1, padding="SAME")
    y = tf.reshape(y, [b, c, n])
    return tf.transpose(y, [0, 2, 1])         # [B, T, C]


class ProductObjective:
    def __init__(self, target, mask, gamma_period_steps, population="E",
                 stab_weight=0.01, max_rate=150.0):
        self.target = tf.convert_to_tensor(target)
        self.mask = tf.convert_to_tensor(mask)
        self.window = int(gamma_period_steps)
        self.population = population
        self.stab_weight = float(stab_weight)
        self.max_rate = float(max_rate)

    def readout(self, predictions):
        rate = predictions.firing_rates[self.population]
        return moving_average(rate, self.window)

    def __call__(self, predictions, network):
        rate = predictions.firing_rates[self.population]
        avg = self.readout(predictions)
        dtype = avg.dtype
        # защита от расходимости: нефинитные частоты -> большой конечный штраф
        finite = tf.math.is_finite(avg)
        avg = tf.where(finite, avg, tf.cast(1e3, dtype))
        err = avg - tf.cast(self.target, dtype)
        m = tf.cast(self.mask, dtype)
        m_b = tf.broadcast_to(m, tf.shape(err))
        denom = tf.reduce_sum(m_b) + 1e-12
        loss = tf.reduce_sum(m_b * err**2) / denom
        # гладкий штраф за большие частоты (уводит от области расходимости)
        if self.stab_weight > 0:
            rate_f = tf.where(tf.math.is_finite(rate), rate, tf.cast(1e3, dtype))
            excess = tf.nn.relu(rate_f - tf.cast(self.max_rate, dtype))
            loss = loss + self.stab_weight * tf.reduce_mean(excess**2)
        return loss
