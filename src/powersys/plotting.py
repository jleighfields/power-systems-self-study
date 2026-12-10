"""Plotly helpers shared by the notebooks."""


import numpy as np
import plotly.graph_objects as go
import polars as pl

# Colorblind-friendly palette (Okabe-Ito order) used across notebooks.
PALETTE = [
    "#0072B2",  # blue
    "#D55E00",  # vermillion
    "#009E73",  # green
    "#CC79A7",  # purple
    "#E69F00",  # orange
    "#56B4E9",  # sky blue
    "#000000",  # black
]

TEMPLATE = "plotly_white"


def style(fig: go.Figure, title: str | None = None, height: int = 420, **layout) -> go.Figure:
    """Apply the course's default layout to a figure.

    Args:
        fig: Figure to style in place.
        title: Figure title.
        height: Height in pixels.
        **layout: Extra keyword arguments for ``fig.update_layout``.

    Returns:
        The same figure, for chaining.
    """
    fig.update_layout(
        template=TEMPLATE,
        title=title,
        height=height,
        margin=dict(l=60, r=20, t=50 if title else 20, b=50),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        **layout,
    )
    return fig


def phasor_diagram(
    phasors: dict[str, complex],
    colors: list[str] | None = None,
    title: str | None = None,
    chain: bool = False,
    show_unit_circle: bool = False,
    limit: float | None = None,
    size: int = 440,
    fig: go.Figure | None = None,
) -> go.Figure:
    """Draw phasors as arrows on the complex plane.

    Args:
        phasors: Mapping of legend label to complex value.
        colors: Arrow colors. Defaults to PALETTE.
        title: Figure title.
        chain: Draw arrows head to tail (KVL sums, power triangles) instead of
            starting every arrow at the origin.
        show_unit_circle: Draw a dashed unit circle for reference.
        limit: Half-width of the square plot window. Fit to the arrows when omitted.
        size: Height of the figure in pixels; the width adds room for the axis labels.
        fig: Existing figure to draw into. A new one is created when omitted.

    Returns:
        The figure.
    """
    fig = fig or go.Figure()
    colors = colors or PALETTE
    start = 0j
    extent = [1e-9]
    for i, (label, z) in enumerate(phasors.items()):
        z = complex(z)
        color = colors[i % len(colors)]
        tail = start if chain else 0j
        tip = tail + z
        # Shaft as a trace so it appears in the legend and has hover text.
        fig.add_trace(
            go.Scatter(
                x=[tail.real, tip.real],
                y=[tail.imag, tip.imag],
                mode="lines",
                line=dict(color=color, width=3),
                name=label,
                hovertemplate=(
                    f"{label}<br>|z| = {abs(z):.4f}<br>∠ = {np.degrees(np.angle(z)):.2f}°"
                    f"<br>{z.real:.4f} {'+' if z.imag >= 0 else '-'} j{abs(z.imag):.4f}"
                    "<extra></extra>"
                ),
            )
        )
        # Arrowhead as an annotation.
        fig.add_annotation(
            x=tip.real,
            y=tip.imag,
            ax=tail.real,
            ay=tail.imag,
            xref="x",
            yref="y",
            axref="x",
            ayref="y",
            showarrow=True,
            arrowhead=2,
            arrowsize=1.2,
            arrowwidth=2.5,
            arrowcolor=color,
            text="",
        )
        extent += [abs(tail.real), abs(tail.imag), abs(tip.real), abs(tip.imag)]
        if chain:
            start = tip
    lim = limit or 1.15 * max(extent)
    if show_unit_circle:
        t = np.linspace(0, 2 * np.pi, 361)
        fig.add_trace(
            go.Scatter(
                x=np.cos(t),
                y=np.sin(t),
                mode="lines",
                line=dict(color="gray", width=1, dash="dash"),
                name="unit circle",
                hoverinfo="skip",
            )
        )
        lim = limit or max(lim, 1.15)
    fig.update_xaxes(
        range=[-lim, lim], zeroline=True, zerolinecolor="gray", title="Real"
    )
    fig.update_yaxes(
        range=[-lim, lim],
        zeroline=True,
        zerolinecolor="gray",
        title="Imaginary",
        scaleanchor="x",
        scaleratio=1,
    )
    style(fig, title=title, height=size)
    fig.update_layout(width=size + 80)
    return fig


def network_diagram(
    buses: pl.DataFrame,
    lines: pl.DataFrame,
    flows_mw: np.ndarray | None = None,
    ratings_mw: np.ndarray | None = None,
    bus_values: np.ndarray | None = None,
    bus_value_label: str = "",
    title: str | None = None,
    height: int = 440,
) -> go.Figure:
    """Draw a one-line diagram with optional flow arrows and bus annotations.

    Args:
        buses: Table with columns bus (1-based label), name, type, x, y.
        lines: Table with columns line, from_bus, to_bus (1-based labels).
        flows_mw: Real-power flow on each line measured at its from end. Arrows
            point in the direction of flow and are labeled in MW.
        ratings_mw: Line ratings. With flows, lines are colored by loading
            (gray below 70%, orange 70 to 100%, vermillion above 100%).
        bus_values: One number per bus shown under the bus name, for example
            voltage magnitude or LMP.
        bus_value_label: Text placed before each bus value, for example "|V| = ".
        title: Figure title.
        height: Height in pixels.

    Returns:
        The figure.
    """
    pos = {b: (x, y) for b, x, y in buses.select("bus", "x", "y").iter_rows()}
    fig = go.Figure()
    for i, (name, f, t) in enumerate(lines.select("line", "from_bus", "to_bus").iter_rows()):
        (x0, y0), (x1, y1) = pos[f], pos[t]
        color, width, label = "#8A8A8A", 3, name
        if flows_mw is not None:
            flow = float(flows_mw[i])
            label = f"{name}: {abs(flow):.0f} MW"
            if ratings_mw is not None:
                loading = abs(flow) / float(ratings_mw[i])
                label += f" ({100 * loading:.0f}%)"
                if loading > 1.0:
                    color = PALETTE[1]
                elif loading > 0.7:
                    color = PALETTE[4]
            width = 2 + 4 * min(abs(flow) / max(np.max(np.abs(flows_mw)), 1e-9), 1.0)
            if flow < 0:
                (x0, y0), (x1, y1) = (x1, y1), (x0, y0)
            # Arrow from 38% to 62% of the line so it does not hide the bus markers.
            fig.add_annotation(
                x=x0 + 0.62 * (x1 - x0), y=y0 + 0.62 * (y1 - y0),
                ax=x0 + 0.38 * (x1 - x0), ay=y0 + 0.38 * (y1 - y0),
                xref="x", yref="y", axref="x", ayref="y", text="",
                showarrow=True, arrowhead=2, arrowsize=1.0, arrowwidth=2.5, arrowcolor=color,
            )
        fig.add_scatter(
            x=[x0, x1], y=[y0, y1], mode="lines", line=dict(color=color, width=width),
            hovertemplate=f"{label}<extra></extra>", showlegend=False,
        )
        fig.add_annotation(
            x=(x0 + x1) / 2, y=(y0 + y1) / 2, text=label, showarrow=False,
            font=dict(size=11, color="#333333"), bgcolor="rgba(255,255,255,0.8)", yshift=12,
        )
    marker_color = {"slack": PALETTE[0], "pv": PALETTE[2], "pq": "#333333"}
    for i, row in enumerate(buses.iter_rows(named=True)):
        text = f"<b>{row['bus']} {row['name']}</b>"
        if bus_values is not None:
            text += f"<br>{bus_value_label}{bus_values[i]:.4g}"
        fig.add_scatter(
            x=[row["x"]], y=[row["y"]], mode="markers",
            marker=dict(size=22, color=marker_color.get(row["type"], "#333333"), symbol="square"),
            hovertemplate=f"bus {row['bus']} ({row['type']})<extra></extra>", showlegend=False,
        )
        fig.add_annotation(
            x=row["x"], y=row["y"], text=text, showarrow=False, yshift=-30, font=dict(size=12),
        )
    xs, ys = buses["x"].to_numpy(), buses["y"].to_numpy()
    fig.update_xaxes(visible=False, range=[xs.min() - 0.6, xs.max() + 0.6])
    fig.update_yaxes(visible=False, range=[ys.min() - 0.7, ys.max() + 0.4])
    return style(fig, title=title, height=height)
