"""Library of equivalent-circuit models, grouped by the physical situation.

Any topology can be typed directly in the circuit language; this library
holds the established models so you can start from the right one and see
what each element stands for. Each entry:

    name, category, circuit, description, meaning (element -> physical role)

The circuit language is open-ended (series '-', parallel 'p(...)', nesting),
so the library is a set of starting points, not a limit.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Model:
    name: str
    category: str
    circuit: str
    description: str
    meaning: dict = field(default_factory=dict)


def _m(name, cat, circ, desc, **meaning):
    return Model(name, cat, circ, desc, meaning)


SE = "Solid electrolyte, blocking electrodes"
SYM = "Symmetric cell, non-blocking (Na|SE|Na, Li|SE|Li)"
MIEC = "Mixed conductors and electronic leakage"
BAT = "Battery and insertion electrodes"
POR = "Porous and composite electrodes"
SOFC = "Fuel cells and oxygen electrodes"
COR = "Corrosion and coatings"
CAP = "Supercapacitors and double layers"
DIEL = "Dielectric relaxation"
SEMI = "Semiconductors and photoelectrodes"
GEN = "General building blocks"

MODELS = [
    # ------------------------------------------------------------- solid electrolytes
    _m("Bulk + grain boundary + electrode", SE, "R0-p(R1,CPE1)-p(R2,CPE2)-CPE3",
       "The standard pellet model at low temperature: two arcs (bulk at MHz, grain boundary at "
       "kHz) and the blocking-electrode spur.",
       R0="leads / high-frequency offset", R1="bulk (grain) resistance",
       CPE1="bulk capacitance, C_eff ~1e-12–1e-11 F", R2="grain-boundary resistance",
       CPE2="grain-boundary capacitance, C_eff ~1e-11–1e-8 F",
       CPE3="blocking electrode double layer, C_eff ~1e-7–1e-5 F"),
    _m("Bulk arc out of range + GB + electrode", SE, "R0-p(R1,CPE1)-CPE2",
       "Higher temperature: the bulk arc lies above the highest frequency, so the intercept R0 "
       "is the bulk resistance.",
       R0="bulk resistance (high-frequency intercept)", R1="grain-boundary resistance",
       CPE1="grain-boundary capacitance", CPE2="blocking electrode"),
    _m("Total resistance + electrode", SE, "R0-CPE1",
       "High temperature or highly conductive samples: only the intercept and the spur remain.",
       R0="total (bulk + GB) resistance", CPE1="blocking electrode"),
    _m("Single arc + electrode", SE, "R0-p(R1,CPE1)-CPE2",
       "Single crystals, glasses or dense ceramics without resolved grain boundaries.",
       R0="leads", R1="sample resistance", CPE1="sample capacitance", CPE2="electrode"),
    _m("Bulk + GB + secondary phase + electrode", SE, "R0-p(R1,CPE1)-p(R2,CPE2)-p(R3,CPE3)-CPE4",
       "A third arc from a secondary phase, a surface layer or electrode contact. Check that "
       "all errors stay small; otherwise the data do not support three arcs.",
       R1="bulk", R2="grain boundary", R3="secondary phase / surface layer / contact",
       CPE4="blocking electrode"),
    _m("Bulk with ideal geometric capacitor", SE, "R0-p(R1,C1)-p(R2,CPE2)-CPE3",
       "Bulk relaxation with an ideal capacitor (n = 1), as expected for a homogeneous bulk; "
       "C1 should equal eps0 eps_r A/L.",
       R1="bulk", C1="geometric (bulk) capacitance", R2="grain boundary", CPE3="electrode"),
    _m("Zarc form (tau-based)", SE, "R0-Zarc1-Zarc2-CPE3",
       "Same physics as the R||CPE model, parametrised by relaxation time; tau and C_eff = tau/R "
       "are less correlated than Q and n.",
       Zarc1="bulk arc", Zarc2="grain-boundary arc", CPE3="electrode"),
    _m("Brick layer, parallel GB path", SE, "R0-p(R1-p(R2,CPE2),CPE1)-CPE3",
       "Nested model (Maxwell-Wagner / brick layer) where the grain-boundary arc sits inside "
       "the bulk branch; for thin, conductive grain boundaries or inhomogeneous ceramics.",
       R1="bulk", CPE1="geometric capacitance of the whole sample", R2="grain boundary",
       CPE2="grain-boundary capacitance", CPE3="electrode"),
    _m("Brick layer with parallel capacitor (resistive pellet)", SE, "p(R1-p(R2,CPE2),C1)-CPE3",
       "For resistive pellets measured to a few MHz (e.g. LATP at room temperature on an MTZ-35): "
       "the high-frequency end is a capacitor in parallel with the whole sample, so there is no "
       "real-axis intercept. C1 holds the geometric and any stray (holder) capacitance; compare "
       "it with eps0·eps_r·A/L before calling it geometric.",
       R1="bulk resistance", C1="geometric + stray capacitance (parallel to the sample)",
       R2="grain-boundary resistance", CPE2="grain-boundary capacitance",
       CPE3="blocking electrode"),
    _m("Partly blocking electrode", SE, "R0-p(R1,CPE1)-p(R2,CPE2)-p(R3,CPE3)",
       "The low-frequency spur bends into an arc: some charge transfer happens at the "
       "electrode (e.g. Na reacting at Au, or moisture).",
       R1="bulk", R2="grain boundary", R3="electrode charge-transfer / leakage resistance",
       CPE3="electrode double layer"),
    _m("Electrode spur with diffusion", SE, "R0-p(R1,CPE1)-p(R2,CPE2)-W1-CPE3",
       "A 45° section before the capacitive rise: diffusion in a porous or mixed-conducting "
       "electrode layer.", W1="semi-infinite diffusion in the electrode", CPE3="double layer"),

    # ------------------------------------------------------------- symmetric cells
    _m("Electrolyte + one interface", SYM, "L0-R0-p(R1,CPE1)",
       "Simplest Na|SE|Na or Li|SE|Li model. Interfacial ASR = R1·A/2 (two interfaces).",
       L0="cable inductance", R0="electrolyte (bulk + GB)", R1="total interfacial resistance",
       CPE1="interfacial capacitance"),
    _m("Bulk + GB + interface", SYM, "L0-R0-p(R1,CPE1)-p(R2,CPE2)-p(R3,CPE3)",
       "Low temperature: bulk and grain-boundary arcs resolved in front of the interface arc.",
       R1="bulk", R2="grain boundary", R3="interface (both electrodes)"),
    _m("Interphase + charge transfer", SYM, "L0-R0-p(R1,CPE1)-p(R2,CPE2)",
       "Two interfacial processes: an interphase/SEI layer (higher frequency) and charge "
       "transfer (lower frequency).",
       R1="interphase (SEI) resistance", R2="charge-transfer resistance"),
    _m("GB + interphase + charge transfer", SYM, "L0-R0-p(R1,CPE1)-p(R2,CPE2)-p(R3,CPE3)",
       "Bulk intercept, grain-boundary arc and two interfacial arcs.",
       R0="bulk", R1="grain boundary", R2="interphase", R3="charge transfer"),
    _m("Interface + finite-space diffusion", SYM, "L0-R0-p(R1,CPE1)-Wo1",
       "Low-frequency capacitive rise after the interface arc: diffusion with a blocking "
       "boundary (e.g. in an alloy anode or interlayer).", Wo1="bounded diffusion"),
    _m("Interface + finite-length diffusion", SYM, "L0-R0-p(R1,CPE1)-Ws1",
       "Low-frequency second arc from diffusion through a layer of finite thickness.",
       Ws1="transmissive diffusion"),
    _m("Interface + Gerischer (constriction / reaction-diffusion)", SYM, "L0-R0-p(R1,CPE1)-G1",
       "Skewed low-frequency arc: current constriction at contact points or coupled "
       "reaction and diffusion.", G1="Gerischer element"),
    _m("Interface with inductive loop", SYM, "L0-R0-p(CPE1,R1,R2-L1)",
       "Low-frequency loop below the real axis, e.g. during plating/stripping or relaxation "
       "of adsorbed species.", R1="charge transfer", R2="R of the relaxing process",
       L1="pseudo-inductance"),

    # ------------------------------------------------------------- mixed conductors
    _m("Ionic + electronic paths (Hebb-Wagner, simplified)", MIEC, "p(R1-CPE1,R2)",
       "Electronic leakage short-circuits the blocking electrodes: the spur bends down to the "
       "real axis at R1·R2/(R1+R2).", R1="ionic resistance", CPE1="ion-blocking electrode",
       R2="electronic resistance"),
    _m("Ionic + electronic paths with bulk capacitance", MIEC, "p(R1-CPE1,R2,C1)",
       "As above with the geometric capacitance; gives a bulk arc followed by a leakage arc.",
       R1="ionic", R2="electronic", C1="geometric capacitance", CPE1="electrode"),
    _m("Jamnik-Maier, ionic arc + leakage", MIEC, "R0-p(R1,CPE1)-p(R2-CPE2,R3)",
       "Bulk arc followed by the electrode response of a mixed conductor with electronic "
       "transference.", R1="bulk", R2="ionic contribution at the electrode",
       CPE2="chemical / double-layer capacitance", R3="electronic leakage"),
    _m("Chemical capacitance (bounded diffusion)", MIEC, "R0-p(R1,CPE1)-Won1",
       "Stoichiometry relaxation in a mixed conductor with blocking contacts (anomalous "
       "diffusion allowed through the exponent n).", Won1="generalised bounded diffusion"),

    # ------------------------------------------------------------- batteries
    _m("Randles (semi-infinite diffusion)", BAT, "R0-p(R1-W1,CPE1)",
       "Charge transfer with semi-infinite diffusion; liquid electrolytes, thick electrodes.",
       R0="electrolyte", R1="charge transfer", W1="Warburg", CPE1="double layer"),
    _m("Randles, finite-space diffusion (insertion)", BAT, "R0-p(R1-Wo1,CPE1)",
       "Insertion electrode: diffusion into a particle/film of finite size ending in a "
       "capacitive rise.", Wo1="bounded diffusion in the active material"),
    _m("Randles, finite-length diffusion", BAT, "R0-p(R1-Ws1,CPE1)",
       "Diffusion through a layer to a reservoir: the low-frequency end closes on the axis.",
       Ws1="transmissive diffusion"),
    _m("Randles, spherical particles", BAT, "R0-p(R1-Wsph1,CPE1)",
       "Diffusion into spherical active-material particles.", Wsph1="spherical diffusion"),
    _m("Anomalous diffusion (generalised Warburg)", BAT, "R0-p(R1-Won1,CPE1)",
       "Diffusion branch with a slope other than 45°: particle size distribution, "
       "heterogeneity.", Won1="generalised finite-space Warburg"),
    _m("SEI + charge transfer + diffusion", BAT, "R0-p(R1,CPE1)-p(R2,CPE2)-Wo1",
       "Classic Li/Na-ion electrode: surface film arc, charge-transfer arc, then diffusion.",
       R1="surface film / SEI", R2="charge transfer", Wo1="solid-state diffusion"),
    _m("SEI + charge transfer + diffusion + insertion capacitance", BAT,
       "R0-p(R1,CPE1)-p(R2,CPE2)-W1-CPE3",
       "Thompson / Barsoukov-type model with a separate intercalation capacitance.",
       W1="diffusion", CPE3="intercalation (differential) capacitance"),
    _m("Full cell, two electrodes + diffusion", BAT, "L0-R0-p(R1,CPE1)-p(R2,CPE2)-p(R3,CPE3)-Wo1",
       "Full cell: inductance, ohmic, anode and cathode arcs (or SEI + two charge-transfer "
       "arcs) and low-frequency diffusion.", R1="arc 1", R2="arc 2", R3="arc 3",
       Wo1="diffusion"),
    _m("Solid-state cell: separator + interfaces", BAT, "L0-R0-p(R1,CPE1)-p(R2,CPE2)-p(R3,CPE3)",
       "All-solid-state cell: separator bulk/GB, anode interface and cathode interface.",
       R1="separator grain boundary", R2="anode interface", R3="cathode interface"),

    # ------------------------------------------------------------- porous electrodes
    _m("Porous electrode, blocking (de Levie)", POR, "R0-TLM1",
       "Ion transport in pores without reaction: 45° line then capacitive rise. Ionic "
       "resistance of the electrode = TLM1_R (appears as R/3 on the real axis).",
       TLM1="ionic resistance + interfacial CPE"),
    _m("Porous electrode with charge transfer", POR, "R0-TLMq1",
       "Pores plus faradaic reaction on the walls; low-frequency limit R/3 + Rct.",
       TLMq1="R ionic, Rct, Q, n of the pore walls"),
    _m("Composite cathode (solid-state)", POR, "R0-p(R1,CPE1)-TLM1",
       "Separator, separator/composite interface and ionic transport in the composite "
       "cathode.", R0="separator", R1="interface", TLM1="ionic transport in composite"),
    _m("Composite cathode with charge transfer", POR, "R0-p(R1,CPE1)-TLMq1",
       "As above, with charge transfer on the active particles in the composite.",
       TLMq1="ionic R, Rct, double layer"),

    # ------------------------------------------------------------- SOFC / oxygen electrodes
    _m("Gerischer cathode (ALS)", SOFC, "R0-G1",
       "Mixed-conducting oxygen electrode limited by surface exchange and bulk diffusion "
       "(Adler-Lane-Steele).", G1="chemical resistance and time constant"),
    _m("Electrolyte arc + Gerischer electrode", SOFC, "R0-p(R1,CPE1)-G1",
       "Grain-boundary or interface arc followed by a Gerischer electrode.",
       R1="grain boundary / interface", G1="electrode"),
    _m("Two electrode processes + gas diffusion", SOFC, "L0-R0-p(R1,CPE1)-p(R2,CPE2)-Ws1",
       "Fuel cell: two electrochemical arcs and a gas-diffusion (finite-length) arc.",
       Ws1="gas-phase diffusion"),

    # ------------------------------------------------------------- corrosion
    _m("Simple corrosion / charge transfer", COR, "R0-p(R1,CPE1)",
       "One time constant: solution resistance, charge transfer (polarisation) resistance and "
       "double layer.", R0="solution", R1="polarisation resistance"),
    _m("Coating with pores", COR, "R0-p(CPE1,R1-p(R2,CPE2))",
       "Organic coating: coating capacitance, pore resistance, and corrosion at the metal "
       "under the pores.", CPE1="coating capacitance", R1="pore resistance",
       R2="charge transfer at the metal", CPE2="double layer at the metal"),
    _m("Coating with pores + diffusion", COR, "R0-p(CPE1,R1-p(R2-W1,CPE2))",
       "As above with diffusion of oxygen or corrosion products.", W1="diffusion"),
    _m("Adsorbed intermediate (inductive loop)", COR, "R0-p(CPE1,R1,R2-L1)",
       "Low-frequency inductive loop from an adsorbed intermediate (pitting, dissolution).",
       L1="pseudo-inductance"),
    _m("Passive film, two layers", COR, "R0-p(R1,CPE1)-p(R2,CPE2)",
       "Bilayer passive film or oxide plus charge transfer.", R1="outer layer", R2="inner layer"),

    # ------------------------------------------------------------- capacitors
    _m("Ideal double-layer capacitor", CAP, "R0-C1", "Series RC.", C1="capacitance"),
    _m("Non-ideal capacitor", CAP, "R0-CPE1", "Series R-CPE.", CPE1="distributed capacitance"),
    _m("Leaky capacitor", CAP, "R0-p(R1,CPE1)", "Self-discharge / leakage in parallel.",
       R1="leakage resistance"),
    _m("Pseudocapacitive electrode", CAP, "R0-p(CPE1,R1-C2)",
       "Double layer in parallel with a faradaic charge-transfer + pseudocapacitance branch.",
       R1="charge transfer", C2="pseudocapacitance"),
    _m("Porous carbon (TLM) + contact", CAP, "R0-p(R1,CPE1)-TLM1",
       "Contact arc followed by the porous-electrode response.", R1="contact",
       TLM1="pore network"),

    # ------------------------------------------------------------- dielectric
    _m("Debye", DIEL, "p(R1,C1)", "Single ideal relaxation."),
    _m("Cole-Cole", DIEL, "Zarc1", "Symmetric broadened relaxation."),
    _m("Cole-Davidson", DIEL, "CD1", "Asymmetric relaxation (high-frequency tail)."),
    _m("Havriliak-Negami", DIEL, "HN1", "General asymmetric, broadened relaxation."),
    _m("Two relaxations + electrode polarisation", DIEL, "Zarc1-Zarc2-CPE1",
       "Two dielectric relaxations followed by electrode polarisation."),
    _m("HN relaxation + electrode polarisation", DIEL, "R0-HN1-CPE1",
       "HN relaxation with series resistance and electrode polarisation."),

    # ------------------------------------------------------------- semiconductors
    _m("Space charge (Mott-Schottky)", SEMI, "R0-p(R1,C1)",
       "Depletion layer capacitance with leakage; use C1 vs bias for Mott-Schottky plots.",
       C1="space-charge capacitance"),
    _m("Photoelectrode with surface states", SEMI, "R0-p(C1,R1,R2-C2)",
       "Bulk space-charge capacitance with charge transfer via surface states.",
       C1="bulk (space charge)", R1="direct transfer", R2="trapping", C2="surface states"),
    _m("Space charge + Helmholtz layer", SEMI, "R0-p(R1,C1)-p(R2,C2)",
       "Space-charge and Helmholtz/electrolyte-side layers in series."),

    # ------------------------------------------------------------- general
    _m("Single RC", GEN, "R0-p(R1,C1)", "One ideal semicircle."),
    _m("Single R-CPE", GEN, "R0-p(R1,CPE1)", "One depressed semicircle."),
    _m("Two R-CPE", GEN, "R0-p(R1,CPE1)-p(R2,CPE2)", "Two depressed semicircles."),
    _m("Three R-CPE", GEN, "R0-p(R1,CPE1)-p(R2,CPE2)-p(R3,CPE3)", "Three depressed semicircles."),
    _m("Voigt chain (4 RC)", GEN, "R0-K1-K2-K3-K4",
       "Measurement model: four Voigt elements (tau-based)."),
    _m("Maxwell (ladder) circuit", GEN, "p(R1,C1,R2-C2,R3-C3)",
       "Parallel RC branches: equivalent to a Voigt chain, other parametrisation."),
    _m("Inductive loop", GEN, "R0-p(R1,L1)-p(R2,CPE2)", "High-frequency inductive artefact."),
]

CATEGORIES = list(dict.fromkeys(m.category for m in MODELS))


def by_category(category: str | None = None) -> list[Model]:
    return [m for m in MODELS if category in (None, "", "All", m.category)]


def find(circuit: str) -> Model | None:
    c = circuit.replace(" ", "")
    return next((m for m in MODELS if m.circuit == c), None)
