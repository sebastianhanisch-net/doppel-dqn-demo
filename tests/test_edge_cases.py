"""Enden der Regler und Sonderfälle."""

import numpy as np
import pytest

import ddq_constants as C
import ddq_visualization as V
from ddq_pdf_export import build_pdf


@pytest.mark.parametrize("sigma", C.RAUSCHEN)
@pytest.mark.parametrize("lr", C.LERNRATEN)
def test_pdf_fuer_jede_einstellung(daten, sigma, lr):
    pdf = build_pdf(daten, sigma, lr)
    assert pdf[:5] == b"%PDF-" and len(pdf) > 1000


def test_raster_bild_ohne_ziel():
    fig = V.build_raster({"a": [], "b": [24, 16]})
    assert any(a.text == "Ziel wird nicht erreicht" for a in fig.layout.annotations)


def test_alle_achsen_fest(daten):
    a, b = daten["verlauf"]["s0.3_lr0.003_d0"], daten["verlauf"]["s0.3_lr0.003_d1"]
    for fig in (V.build_raster({"a": []}), V.build_ueber(a, b), V.build_aktionen(a["Q"][24], b["Q"][24], np.zeros(4))):
        assert all(x.fixedrange for x in list(fig.select_xaxes()) + list(fig.select_yaxes()))
