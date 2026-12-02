"""Конфигурация конъюнктивного множителя.

Параметры нейронов — размерные, из hippocampome (MEC LV Pyramidal для E,
MEC LII Basket для PV). IzhikevichMeanField сам конвертирует их в безразмерные.
Проводимости/реверсы синапсов задаются уже в безразмерных единицах целевой
популяции (см. docs/plans/...-design.md, раздел «Единицы»).
"""

from dataclasses import dataclass, field


def _mec_lv_pyramidal() -> dict:
    return {
        "V_rest": -66.5467924517774,
        "V_T": -32.89007207235856,
        "V_peak": 13.401960177613304,
        "V_reset": -51.20104239894857,
        "Cm": 157.0,
        "K": 0.20529689869515144,
        "A": 0.0002,
        "B": -16.137075111163625,
        "W_jump": 19.0,
        "Delta_I": {"value": 10.0, "trainable": True, "min": 0.5, "max": 40.0},
        "I_ext": {"value": 60.0, "trainable": True, "min": -50.0, "max": 200.0},
    }


def _mec_lii_basket() -> dict:
    return {
        "V_rest": -55.0,
        "V_T": -40.0,
        "V_peak": 25.0,
        "V_reset": -55.0,
        "Cm": 20.0,
        "K": 1.0,
        "A": 0.15,
        "B": 8.0,
        "W_jump": 200.0,
        "Delta_I": {"value": 2.0, "trainable": True, "min": 0.2, "max": 12.0},
        "I_ext": {"value": 5.0, "trainable": True, "min": -20.0, "max": 60.0},
    }


@dataclass
class MultiplierConfig:
    dt: float = 0.05
    n_A: int = 1
    n_B: int = 1
    n_E: int = 1
    n_PV: int = 1

    E_neuron: dict = field(default_factory=_mec_lv_pyramidal)
    PV_neuron: dict = field(default_factory=_mec_lii_basket)

    # Безразмерные проводимости (gsyn*) и реверсы (e_r*) для целевой популяции.
    # B->E AMPA: только субпороговая деполяризация (снимает Mg-блок, не спайкует)
    g_BE: float = 0.5
    g_EE: float = 0.5
    g_EPv: float = 1.0
    # PV->E (GABA): e_r* в единицах E = (-75 - V_rest_E)/|V_rest_E|.
    g_PvE: float = 1.0
    e_r_inh_E: float = -0.128

    # A->E NMDA (в единицах E).
    # Mg-блок: физиологические параметры Jahr-Stevens в безразмерных координатах
    # v (v = (V_mV - V_rest)/|V_rest|, V_rest=-66.5 мВ):
    #   block(v) = 1/(1+62*exp(-4.12*v)) — при v=0 (покой) блок=1.6% (закрыт),
    #   при v=0.3 (20 мВ выше покоя) — 5.3%, при v=0.5 (порог) — 11%.
    # Мultiplicative gain: I_NMDA ∝ A * block(v(B)) ≈ A*B в линейном участке.
    g_AE_nmda: float = 8.0
    tau1_nmda: float = 2.0
    tau2_nmda: float = 40.0
    Mgb: float = 62.0
    av_nmda: float = 4.12
    v_ref: float = 0.0

    # Времена альфа-синапсов (SecondOrder), мс.
    tau1_ampa: float = 1.0
    tau2_ampa: float = 3.0
    tau1_gaba: float = 1.0
    tau2_gaba: float = 5.0

    train_weights: bool = True
    train_nmda_block: bool = True

    integrator: str = "rk4"        # euler | heun | rk4
    integration_mode: str = "network"  # network | split

    # Переопределение B (нС) для E: hippocampome b<0 хрупкий в mean-field.
    # None -> использовать hippocampome значение; >0 -> стабильная адаптация.
    E_B_override: float | None = None
    # Минимумы проводимостей входов (запрет «отключения» одного из входов).
    g_BE_min: float = 0.1
    g_AE_min: float = 0.1
    # Минимумы Mg-блока: держать гейтинг физиологическим (запрет «ослабления»
    # до аддитивного драйва). Mgb>=30 обеспечивает block(rest)<=3%.
    Mgb_min: float = 30.0
    v_ref_min: float = -0.1
    v_ref_max: float = 0.2

    @property
    def e_r_exc_E(self) -> float:
        return (0.0 - self.E_neuron["V_rest"]) / abs(self.E_neuron["V_rest"])

    @property
    def e_r_exc_PV(self) -> float:
        return (0.0 - self.PV_neuron["V_rest"]) / abs(self.PV_neuron["V_rest"])
