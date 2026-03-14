#!/usr/bin/env python
# -*- coding: utf-8 -*-

import math
from typing import List, Dict, Any, Optional
from collections import Counter

import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px


# Todos os itens de checklist presentes no CSV
ALL_CHECK_COLUMNS: List[str] = [
    "Divap em zona de liquidez",
    "Entrada no Retese do Pavio do OB Divap",
    "Gerenciamento",
    "Liquidez confirmada com violação de fundo ou no trdr",
    "Liquidez maior a Favor (opicional)",
    "Open Interest & L/S.ratio",
    "Viéis do Dia/ Contexto",
    "esperar CHOCH micro 1m por exmplo",
]

# Setup DIVAP: trades cuja categoria é APENAS "VALIDO"
DIVAP_CHECK_COLUMNS: List[str] = ALL_CHECK_COLUMNS.copy()

# Setup SMC: trades cuja categoria é "SMC"
# Este setup NÃO leva em conta filtros específicos do DIVAP:
# - CHOCH micro 1m
# - Divap em zona de liquidez
# - Liquidez confirmada com violação...
# - Entrada no Retese do Pavio do OB Divap
SMC_CHECK_COLUMNS: List[str] = [
    "Gerenciamento",
    "Liquidez maior a Favor (opicional)",
    "Open Interest & L/S.ratio",
    "Viéis do Dia/ Contexto",
]


def parse_pl(value: Any) -> float:
    """Converte string monetária (ex: 'US$ 4,90') em float."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.nan
    s = str(value).strip()
    if not s:
        return np.nan
    # Mantém apenas dígitos, sinal e separadores
    filtered = "".join(ch for ch in s if (ch.isdigit() or ch in "-.,"))
    if not filtered:
        return np.nan
    # Remove pontos como milhares e usa vírgula como decimal
    filtered = filtered.replace(".", "")
    filtered = filtered.replace(",", ".")
    try:
        return float(filtered)
    except Exception:
        return np.nan


def load_and_prepare(source: Any) -> pd.DataFrame:
    """Lê o CSV (caminho ou arquivo enviado) e prepara os dados."""
    df = pd.read_csv(source)

    # P/L numérico
    df["pl_num"] = df["P/L"].apply(parse_pl)
    df = df[df["pl_num"].notna() & (df["pl_num"] != 0)].copy()

    # Resultado binário: 1 = Gain, 0 = Loss
    df["Resultado"] = (df["pl_num"] > 0).astype(int)

    # Checklist binário: garantimos que todos os itens existam como 0/1
    for col in ALL_CHECK_COLUMNS:
        if col in df.columns:
            df[col] = (df[col] == "Yes").astype(int)
        else:
            df[col] = 0

    return df


def parse_trade_valido(value: Any) -> Dict[str, bool]:
    """
    Interpreta a coluna 'TRADE VALIDO' em flags:

    Exemplos de valores encontrados:
    - 'VALIDO'
    - 'SMC, VALIDO'
    - 'INVALIDO, SMC'
    - 'CISNE NEGRO, INVALIDO'
    - 'SWING, VALIDO'
    - 'WYCKOFF'
    """
    txt = "" if value is None else str(value).strip()
    # remove aspas extras se vierem do CSV
    txt = txt.strip("'").strip('"')
    parts = [p.strip().upper() for p in txt.split(",") if p.strip()]

    has_valid = "VALIDO" in parts
    has_smc = "SMC" in parts
    has_invalid = "INVALIDO" in parts
    has_swing = "SWING" in parts
    has_wyckoff = "WYCKOFF" in parts

    # Definições de segmento:
    # - Setup DIVAP: categoria é APENAS VALIDO (sem SMC, sem SWING, sem WYCKOFF, sem INVALIDO)
    is_divap = has_valid and not has_smc and not has_invalid and not has_swing and not has_wyckoff and len(parts) == 1

    # - Setup SMC: setups válidos SMC (por ex. 'SMC, VALIDO' ou apenas 'SMC')
    is_smc_valid = has_smc and not has_invalid

    # - Inválidos: qualquer coisa com INVALIDO
    is_invalid = has_invalid

    return {
        "is_divap": is_divap,
        "is_smc_valid": is_smc_valid,
        "is_invalid": is_invalid,
    }


def compute_single_check_stats(df: pd.DataFrame, check_columns: List[str]) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    base_rate = df["Resultado"].mean()

    for col in check_columns:
        yes_mask = df[col] == 1
        no_mask = df[col] == 0

        n_yes = int(yes_mask.sum())
        n_no = int(no_mask.sum())

        p_yes = float(df.loc[yes_mask, "Resultado"].mean()) if n_yes > 0 else np.nan
        p_no = float(df.loc[no_mask, "Resultado"].mean()) if n_no > 0 else np.nan

        lift = p_yes / base_rate if (not math.isnan(p_yes) and base_rate > 0) else np.nan

        # Expectativa financeira (EV) considerando apenas trades com o check marcado
        sub_yes = df.loc[yes_mask]
        wins_yes = sub_yes[sub_yes["Resultado"] == 1]["pl_num"]
        losses_yes = sub_yes[sub_yes["Resultado"] == 0]["pl_num"]
        mean_gain_yes = wins_yes.mean() if not wins_yes.empty else 0.0
        mean_loss_abs_yes = abs(losses_yes).mean() if not losses_yes.empty else 0.0

        if not math.isnan(p_yes):
            p_gain_yes = p_yes
            p_loss_yes = 1 - p_gain_yes
            ev = p_gain_yes * mean_gain_yes - p_loss_yes * mean_loss_abs_yes
        else:
            ev = float("nan")

        rows.append(
            {
                "check": col,
                "n_yes": n_yes,
                "n_no": n_no,
                "p_gain_yes": p_yes,
                "p_gain_no": p_no,
                "lift": lift,
                "ev": ev,
            }
        )

    stats = pd.DataFrame(rows)
    stats = stats.sort_values("lift", ascending=False)
    return stats


def compute_pairs_stats(df: pd.DataFrame, check_columns: List[str]) -> pd.DataFrame:
    base_rate = df["Resultado"].mean()
    rows: List[Dict[str, Any]] = []

    for i in range(len(check_columns)):
        for j in range(i + 1, len(check_columns)):
            a = check_columns[i]
            b = check_columns[j]
            mask = (df[a] == 1) & (df[b] == 1)
            n_ab = int(mask.sum())
            if n_ab == 0:
                continue
            p_ab = float(df.loc[mask, "Resultado"].mean())
            lift_ab = p_ab / base_rate if base_rate > 0 else np.nan
            rows.append(
                {
                    "check_a": a,
                    "check_b": b,
                    "n_ab": n_ab,
                    "p_gain_ab": p_ab,
                    "lift_ab": lift_ab,
                }
            )

    if not rows:
        return pd.DataFrame(columns=["check_a", "check_b", "n_ab", "p_gain_ab", "lift_ab"])

    stats = pd.DataFrame(rows)
    stats = stats.sort_values(["p_gain_ab", "n_ab"], ascending=[False, False])
    return stats


def compute_phi_correlations(df: pd.DataFrame, check_columns: List[str]) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []

    for col in check_columns:
        x = df[col]
        y = df["Resultado"]

        a = int(((x == 1) & (y == 1)).sum())
        b = int(((x == 1) & (y == 0)).sum())
        c = int(((x == 0) & (y == 1)).sum())
        d = int(((x == 0) & (y == 0)).sum())

        denom = (a + b) * (c + d) * (a + c) * (b + d)
        if denom == 0:
            phi = np.nan
        else:
            phi = (a * d - b * c) / math.sqrt(float(denom))

        rows.append(
            {
                "check": col,
                "phi": phi,
                "a": a,
                "b": b,
                "c": c,
                "d": d,
            }
        )

    return pd.DataFrame(rows).sort_values("phi", ascending=False)


def render_segment(
    df: pd.DataFrame,
    check_columns: List[str],
    titulo: str,
    comparison_df: Optional[pd.DataFrame] = None,
) -> None:
    """Renderiza toda a análise (KPIs, gráficos, tabelas) para um subconjunto de trades."""
    if df.empty:
        st.info(f"Sem trades para o segmento **{titulo}** com os filtros atuais.")
        return

    base_rate = df["Resultado"].mean()
    n_trades = len(df)
    n_gains = int(df["Resultado"].sum())
    n_losses = n_trades - n_gains

    single_stats = compute_single_check_stats(df, check_columns)
    pair_stats = compute_pairs_stats(df, check_columns)
    phi_df = compute_phi_correlations(df, check_columns)

    # ==== Layout em abas dentro do setup ====
    (
        tab_resumo,
        tab_checklist,
        tab_correlacao,
        tab_combos,
        tab_filtros,
        tab_simulacao,
        tab_montecarlo,
    ) = st.tabs(
        [
            "Visão geral",
            "Itens do checklist",
            "Correlação",
            "Combinações",
            "Filtros de sobrevivência",
            "Simulação de trade",
            "Monte Carlo",
        ]
    )

    # ==== KPI cards ====
    with tab_resumo:
        st.markdown(f"### Visão geral – {titulo}")
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Trades válidos", f"{n_trades}")
        col2.metric("Taxa de acerto geral", f"{base_rate*100:.1f}%")
        col3.metric("Gains / Losses", f"{n_gains} / {n_losses}")

        # Métricas de performance
        wins = df[df["pl_num"] > 0]["pl_num"]
        losses = df[df["pl_num"] < 0]["pl_num"]

        if not losses.empty and losses.sum() != 0:
            profit_factor = wins.sum() / abs(losses.sum())
        else:
            profit_factor = float("nan")

        expectancy = df["pl_num"].mean() if not df["pl_num"].empty else float("nan")

        if not wins.empty and not losses.empty and losses.mean() != 0:
            payoff = wins.mean() / abs(losses.mean())
        else:
            payoff = float("nan")

        col4.metric(
            "Profit Factor",
            f"{profit_factor:.2f}" if not math.isnan(profit_factor) else "-",
            help="Soma dos ganhos dividida pela soma absoluta das perdas. Acima de 1 indica sistema lucrativo.",
        )

        c5, c6 = st.columns(2)
        c5.metric(
            "Expectativa por trade",
            f"{expectancy:.2f}" if not math.isnan(expectancy) else "-",
            help="Média de resultado por trade (ganhos e perdas juntos).",
        )
        c6.metric(
            "Payoff Ratio",
            f"{payoff:.2f}" if not math.isnan(payoff) else "-",
            help="Média de ganho dividida pela média de perda em valor absoluto.",
        )

        # Evolução do winrate ao longo dos trades deste setup
        st.markdown("#### Evolução da taxa de acerto ao longo dos trades")
        evol = df.sort_index().copy()
        evol["Índice do trade"] = range(1, len(evol) + 1)
        evol["Winrate acumulado"] = evol["Resultado"].expanding().mean()

        fig_evol = px.line(
            evol,
            x="Índice do trade",
            y="Winrate acumulado",
            labels={"Índice do trade": "Trade (ordem no histórico)", "Winrate acumulado": "Taxa de acerto acumulada"},
            title="Linha do tempo da taxa de acerto neste setup",
        )
        fig_evol.update_yaxes(tickformat=".0%")
        st.plotly_chart(fig_evol, use_container_width=True, key=f"evol_{titulo}")

        # Curva de equity (capital acumulado)
        st.markdown("#### Curva de Equity (capital acumulado)")
        equity = df.sort_index().copy()
        equity["Índice do trade"] = range(1, len(equity) + 1)
        equity["Equity acumulada"] = equity["pl_num"].cumsum()

        fig_eq = px.line(
            equity,
            x="Índice do trade",
            y="Equity acumulada",
            labels={"Índice do trade": "Trade (ordem no histórico)", "Equity acumulada": "Capital acumulado"},
            title="Evolução do capital ao longo dos trades deste setup",
        )
        st.plotly_chart(fig_eq, use_container_width=True, key=f"equity_{titulo}")

        # Análise de streaks (sequências de wins e losses)
        st.markdown("#### Sequências de wins e losses (streaks)")
        seq = df.sort_index()["Resultado"].tolist()
        win_streaks: Counter[int] = Counter()
        loss_streaks: Counter[int] = Counter()
        if seq:
            cur_val = seq[0]
            cur_len = 1
            for v in seq[1:]:
                if v == cur_val:
                    cur_len += 1
                else:
                    if cur_val == 1:
                        win_streaks[cur_len] += 1
                    else:
                        loss_streaks[cur_len] += 1
                    cur_val = v
                    cur_len = 1
            # último streak
            if cur_val == 1:
                win_streaks[cur_len] += 1
            else:
                loss_streaks[cur_len] += 1

        streak_rows: List[Dict[str, Any]] = []
        for length, freq in sorted(win_streaks.items()):
            streak_rows.append({"Tipo": "Win", "Tamanho da sequência": length, "Frequência": freq})
        for length, freq in sorted(loss_streaks.items()):
            streak_rows.append({"Tipo": "Loss", "Tamanho da sequência": length, "Frequência": freq})

        if streak_rows:
            streak_df = pd.DataFrame(streak_rows)
            fig_streaks = px.bar(
                streak_df,
                x="Tamanho da sequência",
                y="Frequência",
                color="Tipo",
                barmode="group",
                title="Distribuição de sequências de Wins e Losses",
                labels={"Tamanho da sequência": "Tamanho da sequência consecutiva"},
            )
            st.plotly_chart(fig_streaks, use_container_width=True, key=f"streaks_{titulo}")

        # Probabilidade histórica de Gain após um Loss
        gain_after_loss = float("nan")
        if len(seq) >= 2:
            after_loss = [seq[i] for i in range(1, len(seq)) if seq[i - 1] == 0]
            if after_loss:
                gain_after_loss = sum(after_loss) / len(after_loss)

        if not math.isnan(gain_after_loss):
            st.metric(
                "Chance histórica de Gain logo após um Loss",
                f"{gain_after_loss*100:.1f}%",
            )

        # Drawdown de Win Rate (em relação ao pico histórico)
        st.markdown("#### Drawdown de Win Rate (confiança técnica)")
        dd = evol.copy()
        dd["Winrate pico"] = dd["Winrate acumulado"].cummax()

        fig_dd = px.line(
            dd,
            x="Índice do trade",
            y=["Winrate acumulado", "Winrate pico"],
            labels={
                "Índice do trade": "Trade (ordem no histórico)",
                "value": "Taxa de acerto",
                "variable": "Série",
            },
            title="Win Rate atual vs pico histórico",
        )
        fig_dd.update_yaxes(tickformat=".0%")
        fig_dd.add_hline(
            y=0.4,
            line_dash="dash",
            line_color="red",
            annotation_text="Alerta 40% de Win Rate",
            annotation_position="bottom right",
        )
        st.plotly_chart(fig_dd, use_container_width=True, key=f"dd_{titulo}")

        # Curva de equity (capital acumulado)
        st.markdown("#### Curva de Equity (capital acumulado)")
        equity = df.sort_index().copy()
        equity["Índice do trade"] = range(1, len(equity) + 1)
        equity["Equity acumulada"] = equity["pl_num"].cumsum()

        fig_eq = px.line(
            equity,
            x="Índice do trade",
            y="Equity acumulada",
            labels={"Índice do trade": "Trade (ordem no histórico)", "Equity acumulada": "Capital acumulado"},
            title="Evolução do capital ao longo dos trades deste setup",
        )
        st.plotly_chart(fig_eq, use_container_width=True)

        # Comparação entre setups (somente quando fornecido pelo main)
        if comparison_df is not None and not comparison_df.empty:
            st.markdown("#### Comparação da evolução do winrate entre setups")
            fig_comp = px.line(
                comparison_df,
                x="trade_idx",
                y="cum_winrate",
                color="segment",
                labels={
                    "trade_idx": "Trade (ordem no histórico)",
                    "cum_winrate": "Taxa de acerto acumulada",
                    "segment": "Setup",
                },
                title="Evolução comparada do winrate: Geral vs DIVAP vs SMC",
            )
            fig_comp.update_yaxes(tickformat=".0%")
            st.plotly_chart(fig_comp, use_container_width=True, key="evol_comparada_setups")

    # ==== Checklist: barras + tabela ====
    with tab_checklist:
        st.subheader("Taxa de acerto: geral vs. cada item do checklist")

        bars_df = single_stats.copy()
        bars_df["Taxa base"] = base_rate
        bars_df["Item marcado"] = bars_df["p_gain_yes"]

        plot_df = bars_df.melt(
            id_vars=["check"],
            value_vars=["Taxa base", "Item marcado"],
            var_name="Tipo",
            value_name="Taxa de Gain",
        )

        fig_bar = px.bar(
            plot_df,
            x="check",
            y="Taxa de Gain",
            color="Tipo",
            barmode="group",
            title="Comparação entre taxa de acerto geral e taxa quando marco o item",
            labels={"check": "Item do checklist", "Taxa de Gain": "Chance de Gain"},
        )
        fig_bar.update_layout(xaxis_tickangle=-35)
        st.plotly_chart(fig_bar, use_container_width=True, key=f"bar_checklist_{titulo}")

        st.caption(
            "Passe o mouse nas barras para ver os valores exatos. "
            "Se a barra do item estiver **acima** da linha geral, esse item está ajudando sua taxa de acerto."
        )

        st.subheader("Resumo numérico por item do checklist")
        show_cols = ["check", "n_yes", "n_no", "p_gain_yes", "p_gain_no", "lift", "ev"]
        table = single_stats[show_cols].copy()
        table["p_gain_yes"] = (table["p_gain_yes"] * 100).round(1)
        table["p_gain_no"] = (table["p_gain_no"] * 100).round(1)
        table["lift"] = table["lift"].round(3)
        table["ev"] = table["ev"].round(2)
        table = table.rename(
            columns={
                "check": "Item do checklist",
                "n_yes": "Qtd trades com item marcado",
                "n_no": "Qtd trades sem o item",
                "p_gain_yes": "Chance de Gain quando marco [%]",
                "p_gain_no": "Chance de Gain quando NÃO marco [%]",
                "lift": "Impacto relativo (lift)",
                "ev": "Expectativa financeira (EV)",
            }
        )
        st.dataframe(table, use_container_width=True)

        st.caption(
            "Leitura rápida: se a **chance de Gain quando marco** for maior que a **taxa geral**, "
            "esse item tende a ser um viés vencedor. "
            "O **Impacto relativo (lift)** mostra o quanto isso aumenta em relação à média (1 = igual à média)."
        )

        # Setup Score (soma de checks marcados)
        st.markdown("#### Setup Score (aderência ao setup)")
        score_df = df.copy()
        score_df["Setup Score"] = score_df[check_columns].sum(axis=1)

        fig_score = px.scatter(
            score_df,
            x="Setup Score",
            y="pl_num",
            color=score_df["Resultado"].map({1: "Gain", 0: "Loss"}),
            labels={"pl_num": "Resultado (P/L)", "color": "Resultado"},
            title="Correlação entre Setup Score (nº de checks marcados) e resultado do trade",
        )
        st.plotly_chart(fig_score, use_container_width=True, key=f"scatter_score_{titulo}")

        # Win rate médio por Setup Score
        agg = (
            score_df.groupby("Setup Score")["Resultado"]
            .mean()
            .reset_index()
            .rename(columns={"Resultado": "Winrate médio"})
        )
        fig_score_win = px.bar(
            agg,
            x="Setup Score",
            y="Winrate médio",
            labels={"Winrate médio": "Taxa de acerto média"},
            title="Taxa de acerto média por Setup Score",
        )
        fig_score_win.update_yaxes(tickformat=".0%")
        st.plotly_chart(fig_score_win, use_container_width=True, key=f"bar_score_win_{titulo}")

    # ==== Correlação ====
    with tab_correlacao:
        st.subheader("Correlação entre cada item e o resultado (o quanto ele conversa com o Gain/Loss)")

        phi_display = phi_df[["check", "phi"]].copy()
        phi_display["phi"] = phi_display["phi"].round(3)

        fig_phi_bar = px.bar(
            phi_display,
            x="check",
            y="phi",
            title="Força de ligação de cada item com resultado (Gain=1)",
            labels={"check": "Item do checklist", "phi": "Correlação (quanto mais longe de 0, mais forte)"},
        )
        fig_phi_bar.update_layout(xaxis_tickangle=-35)
        st.plotly_chart(fig_phi_bar, use_container_width=True, key=f"phi_bar_{titulo}")

        heat_df = phi_display.set_index("check")
        fig_heat = px.imshow(
            heat_df,
            text_auto=True,
            aspect="auto",
            color_continuous_scale="RdBu",
            origin="lower",
            labels={"color": "Correlação"},
            title="Mapa de calor: correlação de cada item com o resultado (Gain=1)",
        )
        st.plotly_chart(fig_heat, use_container_width=True, key=f"phi_heat_{titulo}")

        st.caption(
            "Interpretação simples: valores **mais perto de +1** significam que, quando o item está presente, "
            "é mais comum o trade dar Gain. Valores próximos de 0 indicam que o item praticamente não faz diferença."
        )

    # ==== Combinações ====
    with tab_combos:
        st.subheader("Principais combinações de 2 itens (onde seu edge aparece de verdade)")

        if not pair_stats.empty:
            min_n = st.slider(
                "Mínimo de trades para considerar a combinação (quanto maior, mais confiável)",
                1,
                20,
                3,
                1,
                key=f"min_n_{titulo}",
            )
            top_k = st.slider(
                "Quantidade de combinações a mostrar (Top K)",
                3,
                20,
                10,
                1,
                key=f"top_k_{titulo}",
            )

            filt_pairs = pair_stats[pair_stats["n_ab"] >= min_n].copy()
            if filt_pairs.empty:
                st.info("Nenhuma combinação com esse mínimo de trades.")
            else:
                show_pairs = filt_pairs.head(top_k).copy()
                show_pairs["p_gain_ab"] = (show_pairs["p_gain_ab"] * 100).round(1)
                show_pairs["lift_ab"] = show_pairs["lift_ab"].round(3)
                show_pairs = show_pairs.rename(
                    columns={
                        "check_a": "Item A",
                        "check_b": "Item B",
                        "n_ab": "Qtd trades com A e B marcados",
                        "p_gain_ab": "Chance de Gain com A e B juntos [%]",
                        "lift_ab": "Impacto relativo da dupla (lift)",
                    }
                )
                st.dataframe(show_pairs, use_container_width=True)

                st.caption(
                    "Estas combinações mostram onde, na prática, você tem **mais chance de Gain** "
                    "quando segue dois itens ao mesmo tempo. "
                    "Priorize as combinações com **mais trades** (amostra maior) e **maior chance de Gain**."
                )
        else:
            st.info("Não há dados suficientes para combinações de 2 checks.")

    # ==== Filtros de sobrevivência ====
    with tab_filtros:
        st.subheader("Filtros de sobrevivência (quando o item está ausente)")

        filters_df = single_stats.copy()
        filters_df = filters_df[filters_df["p_gain_no"].notna()].copy()
        filters_df = filters_df.sort_values("p_gain_no")
        filters_df["p_gain_no"] = (filters_df["p_gain_no"] * 100).round(1)
        filters_df = filters_df.rename(
            columns={
                "check": "Item do checklist",
                "p_gain_no": "Chance de Gain quando NÃO marco [%]",
                "n_no": "Qtd trades sem o item",
            }
        )

        st.dataframe(
            filters_df[
                ["Item do checklist", "Qtd trades sem o item", "Chance de Gain quando NÃO marco [%]"]
            ],
            use_container_width=True,
        )

        st.caption(
            "Itens cuja ausência leva a chance de Gain para **menos de ~30%** podem ser tratados como filtros fortes "
            "para evitar setups de baixa probabilidade."
        )

    # ==== Simulação de trade com checklist ====
    with tab_simulacao:
        st.subheader("Simulação de probabilidade de Gain para um novo trade")

        st.markdown(
            "Marque abaixo os itens do checklist que o trade **respeita**. "
            "A probabilidade é calculada olhando apenas para os trades históricos "
            "que também tinham **todos esses itens marcados** neste setup."
        )

        # Interface de seleção de checks (checkboxes)
        selected_checks: List[str] = []
        cols = st.columns(3)
        for idx, col_name in enumerate(check_columns):
            col_container = cols[idx % 3]
            with col_container:
                checked = st.checkbox(col_name, key=f"sim_{titulo}_{col_name}")
                if checked:
                    selected_checks.append(col_name)

        base_rate_pct = base_rate * 100 if not math.isnan(base_rate) else float("nan")

        if not selected_checks:
            st.info(
                f"Nenhum item marcado. A probabilidade de Gain é a **taxa geral deste setup**, "
                f"que hoje está em **{base_rate_pct:.1f}%**."
            )
        else:
            mask_sim = pd.Series(True, index=df.index)
            for c in selected_checks:
                mask_sim &= df[c] == 1

            df_sim = df[mask_sim].copy()
            n_sim = len(df_sim)

            if n_sim == 0:
                st.warning(
                    "Não existe nenhum trade histórico neste setup que tenha **todos** esses itens marcados ao mesmo tempo. "
                    "Use essa configuração com cautela ou reduza o número de filtros."
                )
            else:
                win_rate_sim = df_sim["Resultado"].mean()
                win_rate_sim_pct = win_rate_sim * 100
                lift_sim = win_rate_sim / base_rate if base_rate > 0 else float("nan")

                # Destaque grande e colorido para a probabilidade de Gain do conjunto selecionado
                col_left, col_mid, col_right = st.columns(3)
                color = "red" if win_rate_sim < 0.5 else "limegreen"
                with col_mid:
                    st.markdown(
                        f"<div style='text-align:center;'>"
                        f"<div style='font-size:0.9rem; color:#cccccc;'>Probabilidade histórica de Gain com este conjunto</div>"
                        f"<div style='font-size:2.4rem; font-weight:700; color:{color};'>{win_rate_sim_pct:.1f}%</div>"
                        f"</div>",
                        unsafe_allow_html=True,
                    )

                st.markdown(
                    f"- **Itens marcados**: {', '.join(selected_checks)}  \n"
                    f"- **Trades históricos com esse perfil**: `{n_sim}`  \n"
                    f"- **Impacto relativo vs. taxa geral (lift)**: "
                    f"{lift_sim:.2f}×" if not math.isnan(lift_sim) else "-",
                )

                st.caption(
                    "Interpretação: se você abrir um trade novo marcando exatamente estes itens, "
                    "ele ficará estatisticamente parecido com esses trades históricos. "
                    "Use o número de trades como indicador de confiança: amostras pequenas são mais frágeis."
                )

    # ==== Simulação de Monte Carlo ====
    with tab_montecarlo:
        st.subheader("Simulação de Monte Carlo para os próximos trades")

        if df.empty:
            st.info("Não há trades suficientes neste setup para rodar a simulação.")
        else:
            wins = df[df["pl_num"] > 0]["pl_num"]
            losses = df[df["pl_num"] < 0]["pl_num"]

            p_win = df["Resultado"].mean()
            mean_gain = wins.mean() if not wins.empty else 0.0
            mean_loss = losses.mean() if not losses.empty else 0.0  # valor negativo

            # Destaque visual grande para a taxa de acerto
            col_a, col_b, col_c = st.columns(3)
            with col_b:
                st.metric("Taxa de acerto histórica deste setup", f"{p_win*100:.1f}%")

            st.markdown(
                f"- **Média de Gain**: **{mean_gain:.2f}**  \n"
                f"- **Média de Loss**: **{mean_loss:.2f}**"
            )

            num_paths = st.slider(
                "Número de cenários simulados",
                min_value=20,
                max_value=300,
                value=100,
                step=10,
                key=f"mc_paths_{titulo}",
            )
            horizon = st.slider(
                "Número de trades futuros a simular",
                min_value=20,
                max_value=200,
                value=50,
                step=10,
                key=f"mc_horizon_{titulo}",
            )

            if mean_gain == 0 and mean_loss == 0:
                st.info("Não há dados suficientes de ganhos/perdas para simular cenários futuros.")
            else:
                import numpy as np

                trade_idx = np.arange(1, horizon + 1)
                all_paths: List[Dict[str, Any]] = []
                rng = np.random.default_rng()

                for sim_id in range(num_paths):
                    draws = rng.random(horizon)
                    results = np.where(draws < p_win, mean_gain, mean_loss)
                    equity_path = results.cumsum()
                    for t, eq in zip(trade_idx, equity_path):
                        all_paths.append({"sim": f"Sim {sim_id+1}", "trade_idx": int(t), "equity": float(eq)})

                sim_df = pd.DataFrame(all_paths)

                fig_mc = px.line(
                    sim_df,
                    x="trade_idx",
                    y="equity",
                    color="sim",
                    labels={"trade_idx": "Trade futuro", "equity": "Capital simulado", "sim": "Cenário"},
                    title=f"{num_paths} cenários possíveis para os próximos {horizon} trades",
                )
                fig_mc.update_traces(line=dict(width=1), opacity=0.25)
                st.plotly_chart(fig_mc, use_container_width=True, key=f"mc_{titulo}")

                finais = sim_df[sim_df["trade_idx"] == horizon]["equity"]
                if not finais.empty:
                    p10 = finais.quantile(0.1)
                    p50 = finais.quantile(0.5)
                    p90 = finais.quantile(0.9)
                    st.markdown(
                        f"**Resumo dos resultados ao final de {horizon} trades:**  \n"
                        f"- Cenário pessimista (10% pior): **{p10:.2f}**  \n"
                        f"- Cenário mediano (50%): **{p50:.2f}**  \n"
                        f"- Cenário otimista (10% melhor): **{p90:.2f}**"
                    )


def main() -> None:
    st.set_page_config(
        page_title="Dashboard Bayesiano de Trading",
        layout="wide",
    )

    # Estilo global para dar destaque visual aos gráficos (caixas mais escuras ao redor)
    st.markdown(
        """
        <style>
        .stPlotlyChart {
            padding: 0.75rem 0.75rem 0.5rem 0.75rem;
            margin-bottom: 1.25rem;
            border-radius: 8px;
            background-color: #101010; /* preto bem escuro */
            border: 1px solid #333333; /* cinza escuro para separar as áreas */
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.sidebar.header("Configurações")
    default_path = "allTrades.csv"
    path = st.sidebar.text_input("Caminho do arquivo CSV", value=default_path)

    uploaded = st.sidebar.file_uploader("Ou envie um CSV", type=["csv"])

    source = uploaded if uploaded is not None else path

    try:
        df = load_and_prepare(source)
    except Exception as e:
        st.error(f"Erro ao ler o arquivo: {e}")
        st.stop()

    # Filtros adicionais: Mês (MES) e Direção (L/S)
    st.sidebar.markdown("---")
    st.sidebar.subheader("Filtros de tempo e direção")

    if "MES" in df.columns:
        meses_disponiveis = sorted([m for m in df["MES"].dropna().unique()])
    else:
        meses_disponiveis = []

    if meses_disponiveis:
        meses_selecionados = st.sidebar.multiselect(
            "Meses",
            options=meses_disponiveis,
            default=meses_disponiveis,
        )
    else:
        meses_selecionados = []

    if "L/S" in df.columns:
        direcoes_disponiveis = sorted([d for d in df["L/S"].dropna().unique()])
    else:
        direcoes_disponiveis = []

    if direcoes_disponiveis:
        direcoes_selecionados = st.sidebar.multiselect(
            "Direção (LONG / SHORT)",
            options=direcoes_disponiveis,
            default=direcoes_disponiveis,
        )
    else:
        direcoes_selecionados = []

    # Aplica filtros
    mask = pd.Series(True, index=df.index)
    if meses_selecionados:
        mask &= df["MES"].isin(meses_selecionados)
    if direcoes_selecionados:
        mask &= df["L/S"].isin(direcoes_selecionados)

    df = df[mask].copy()

    if df.empty:
        st.warning("Nenhum trade válido após aplicar os filtros (Mês / LONG-SHORT).")
        st.stop()

    # Segmentação por tipo de setup, usando a coluna 'TRADE VALIDO'
    if "TRADE VALIDO" in df.columns:
        flags = df["TRADE VALIDO"].apply(parse_trade_valido)
        flag_df = pd.DataFrame(list(flags))
        # Garante que o índice dos flags acompanha exatamente o índice do df original
        flag_df.index = df.index

        df_divap = df[flag_df["is_divap"].values].copy()
        df_smc = df[flag_df["is_smc_valid"].values].copy()
        df_invalidos = df[flag_df["is_invalid"].values].copy()
    else:
        df_divap = df.copy()
        df_smc = df[0:0].copy()
        df_invalidos = df[0:0].copy()

    # Construção da curva de winrate acumulado para comparação entre setups (Geral, DIVAP, SMC)
    comp_rows: List[Dict[str, Any]] = []

    def add_segment_curve(sub_df: pd.DataFrame, name: str) -> None:
        if sub_df.empty:
            return
        tmp = sub_df.sort_index().copy()
        tmp["trade_idx"] = range(1, len(tmp) + 1)
        tmp["cum_winrate"] = tmp["Resultado"].expanding().mean()
        for _, row in tmp[["trade_idx", "cum_winrate"]].iterrows():
            comp_rows.append(
                {
                    "segment": name,
                    "trade_idx": int(row["trade_idx"]),
                    "cum_winrate": float(row["cum_winrate"]),
                }
            )

    add_segment_curve(df, "Geral")
    add_segment_curve(df_divap, "DIVAP")
    add_segment_curve(df_smc, "SMC")

    comparison_df = pd.DataFrame(comp_rows) if comp_rows else pd.DataFrame(
        columns=["segment", "trade_idx", "cum_winrate"]
    )

    st.sidebar.markdown("---")
    st.sidebar.subheader("Escolha o Setup para analisar")
    setup_option = st.sidebar.radio(
        "Setup",
        options=["Geral (todos)", "Setup DIVAP", "Setup SMC", "Inválidos"],
        index=0,
    )

    if setup_option == "Geral (todos)":
        # Na visão geral, mostramos também a comparação de evolução de winrate entre setups
        render_segment(df, ALL_CHECK_COLUMNS, "Geral (todos os setups)", comparison_df=comparison_df)
    elif setup_option == "Setup DIVAP":
        render_segment(df_divap, DIVAP_CHECK_COLUMNS, "Setup DIVAP – apenas trades VALIDO")
    elif setup_option == "Setup SMC":
        render_segment(df_smc, SMC_CHECK_COLUMNS, "Setup SMC – sem filtros específicos de DIVAP")
    else:
        render_segment(df_invalidos, ALL_CHECK_COLUMNS, "Trades inválidos (para entender onde erra)")


if __name__ == "__main__":
    main()

