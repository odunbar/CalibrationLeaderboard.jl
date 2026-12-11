# The "Forcing | Dynamics | Observed statistics" figure frame shared by combined_forward_map.jl (Figure A) and the posterior / optimizer
# pushforward figures (viz_posterior.jl, viz_optimizer.jl).
#
#   +----------------+          +-----------------------------------+
#   |    Forcing     | Dynamics |        Observed statistics        |
#   |  panel 1 (row) |  ----->  |  panel 2 (row)  |  panel 3 (row)  |     one row per experiment / figure
#   +----------------+          +-----------------------------------+
#                       legend strip
#
# `framed_figure(col1, col23, arrow_labels; legend_entries)` takes the panels (built by the caller, inside
# `Plots.with(; GRID_DEFAULTS...)`) and returns the figure: a framed box around column 1 ("Forcing"), a framed box around columns 2-3
# ("Observed statistics"), and between them one tall panel with the heading "Dynamics" and a right arrow per row, labelled with the model
# name. The boxes and the arrows are placed from the laid-out figure itself (see `frame_geometry`), so any number of rows works.
#
# Include AFTER viz_common.jl (this file includes it if that has not happened).

@isdefined(VIZ_DEFAULTS) || include(joinpath(@__DIR__, "viz_common.jl"))

########################################################################
##################### Fonts, line widths, plot defaults #################
########################################################################

const FONT_BUMP = 2    # points added to every font size of VIZ_DEFAULTS in these figures ...
const FONT_MULT = 1.5  # ... and then multiplied by this
const LW_BUMP = 2.5    # line widths of these figures, relative to viz_common.jl's lwidth
const MS_BUMP = 1.4    # marker sizes
lw(x) = LW_BUMP * lwidth(x)

# Plot defaults of these figures: VIZ_DEFAULTS with larger fonts and a smaller top margin.
const GRID_DEFAULTS = merge(VIZ_DEFAULTS, (;
    tickfontsize = round(Int, FONT_MULT * (VIZ_DEFAULTS.tickfontsize + FONT_BUMP)), guidefontsize = round(Int, FONT_MULT * (VIZ_DEFAULTS.guidefontsize + FONT_BUMP)),
    titlefontsize = round(Int, FONT_MULT * (VIZ_DEFAULTS.titlefontsize + FONT_BUMP)), legendfontsize = round(Int, FONT_MULT * (VIZ_DEFAULTS.legendfontsize + FONT_BUMP)),
    top_margin = 4Plots.mm,
))

const HEADING_FONT = round(Int, 1.5 * GRID_DEFAULTS.titlefontsize)   # "Forcing" / "Observed statistics"
const LEGEND_FONT = round(Int, 1.5 * GRID_DEFAULTS.legendfontsize)
const ARROW_LABEL_FONT = round(Int, 1.5 * GRID_DEFAULTS.guidefontsize)   # model name above each arrow

# The L63 statistics, split over the two columns of "Observed statistics": (indices, names, y label).
const L63_GROUPS = [
    (1:3, ["x", "y", "z"], "window mean"),
    (4:9, ["xx", "yy", "zz", "xy", "xz", "yz"], "window (co)variance"),
]

function ymargins!(p; frac = 0.06)
    lo, hi = ylims(p)
    ylims!(p, lo - frac * (hi - lo), hi + frac * (hi - lo))
end

########################################################################
############################ Small panels ################################
########################################################################

const NO_MARGINS = (left_margin = 0Plots.mm, right_margin = 0Plots.mm, top_margin = 0Plots.mm, bottom_margin = 0Plots.mm)

# Legend strip below the grid (the data panels carry no legends). `entries`: (label, color) or (label, color, width, alpha).
function legend_panel(entries)
    p = plot(; framestyle = :none, legend = :top, legendcolumns = 2, legendfontsize = LEGEND_FONT, xlims = (0, 1), ylims = (0, 1), NO_MARGINS...)
    for e in entries
        label, color = e[1], e[2]
        width = length(e) >= 3 ? e[3] : 4.0
        alpha = length(e) >= 4 ? e[4] : 1.0
        plot!(p, [NaN], [NaN]; color = color, linewidth = lw(width), alpha = alpha, label = label)
    end
    p
end

# Empty panel without margins or axes with a heading (`text_label`).
function spacer_panel(; text_label::AbstractString = "")
    p = plot(; framestyle = :none, legend = false, xlims = (0, 1), ylims = (0, 1), ticks = false, NO_MARGINS...)
    isempty(text_label) || annotate!(p, 0.5, 0.5, Plots.text(text_label, HEADING_FONT, :center))
    p
end

########################################################################
############################ Geometry ###################################
########################################################################
# Panel order of the figure: 1 = "Forcing" header, 2..n+1 = column 1 (one panel per row), n+2 = arrow panel, n+3 = "Observed statistics"
# header, n+4..3n+3 = columns 2-3 (row by row), 3n+4 = legend strip.

mmval(x) = Float64(x.value)

# Plot-area rectangle of subplot i of the laid-out figure, in mm from the top left of the canvas.
function area_mm(fig, i)
    a = Plots.plotarea(fig.subplots[i])
    return (; l = mmval(Plots.left(a)), t = mmval(Plots.top(a)), w = mmval(Plots.width(a)), h = mmval(Plots.height(a)))
end
function bbox_mm(fig, i)
    a = Plots.bbox(fig.subplots[i])
    return (; l = mmval(Plots.left(a)), t = mmval(Plots.top(a)), w = mmval(Plots.width(a)), h = mmval(Plots.height(a)))
end

const HEADER_PX, ROW_PX, LEGEND_PX = 140, 664, 243   # see framed_figure
# Bottom margin of the figure. The padding below the axes of a row (tick labels + x label) that Plots leaves grows with the number of rows
# (measured: 45, 58, 71, 81 mm for n = 1..4 at a 20 mm margin); this tops it up so that every n gets the 81 mm of the 4-row Figure A and the
# x label of the last row is not covered by the legend strip.
bottom_margin_mm(n::Integer) = 20 + max(0, 36 - 13 * (n - 1))
const ARROW_LABEL_GAP_MM = 16.0   # mm between an arrow and the model name above it
const BOX_EDGE = 8.0      # mm between a box and the edge of the canvas / of the arrow column
const BOX_BOTTOM_GAP = 6.0  # mm between the bottom of the boxes and the legend strip

"""
    frame_geometry(fig, n)

Positions, read off the laid-out `fig` (n rows, panels ordered as above): the plot area of the arrow panel and the two boxes, all in
mm from the top left of the canvas, plus the heading row and the centre of the axes of each row.
"""
function frame_geometry(fig, n::Integer)
    arrow, hdr1, legend = n + 2, 1, 3n + 4
    A = area_mm(fig, arrow)
    col1_right = maximum(bbox_mm(fig, i).l + bbox_mm(fig, i).w for i in 2:(n + 1))
    col23_left = minimum(bbox_mm(fig, i).l for i in (n + 3):(3n + 3))
    col23_right = maximum(bbox_mm(fig, i).l + bbox_mm(fig, i).w for i in (n + 3):(3n + 3))
    top = bbox_mm(fig, hdr1).t
    bottom = bbox_mm(fig, legend).t - BOX_BOTTOM_GAP
    box1 = (; l = BOX_EDGE, r = col1_right - BOX_EDGE / 2, t = top, b = bottom)
    box2 = (; l = col23_left + BOX_EDGE / 2, r = col23_right - BOX_EDGE / 2, t = top, b = bottom)
    rows_y = [area_mm(fig, 1 + i).t + area_mm(fig, 1 + i).h / 2 for i in 1:n]   # centre of the axes of row i
    head_y = bbox_mm(fig, hdr1).t + bbox_mm(fig, hdr1).h / 2
    return (; A, box1, box2, rows_y, head_y)
end

########################################################################
############################ The figure #################################
########################################################################

const ARROW_HEADING_FRAC = 0.85   # "Dynamics" is a bit smaller than the other headings: it must fit between the boxes
const BOX_ATTRS = (framestyle = :box, ticks = false, grid = false, legend = false, background_color_subplot = RGBA(1, 1, 1, 0),
    foreground_color_border = INK_COLOR, NO_MARGINS...)

"""
    framed_figure(col1, col23, arrow_labels; legend_entries, width = 2800)

`col1`: the n first-column panels (one per row); `col23`: the 2n panels of the other two columns, row by row; `arrow_labels`: the model
name above the arrow of each row; `legend_entries`: see `legend_panel`. Call inside `Plots.with(; GRID_DEFAULTS...)`.
"""
function framed_figure(col1::AbstractVector, col23::AbstractVector, arrow_labels; legend_entries, width::Integer = 2800)
    n = length(arrow_labels)
    length(col1) == n && length(col23) == 2n || error("framed_figure: expected $(n) panels in column 1 and $(2n) in columns 2-3")
    # Absolute sizes (canvas units, before `figsize`) of the header row, of one data row and of the legend strip. They are those of the
    # 4-row Figure A, and the canvas height follows from the number of rows, so the rows look alike for any n.
    top_block = HEADER_PX + n * ROW_PX
    hf, lf = HEADER_PX / top_block, LEGEND_PX / (top_block + LEGEND_PX)   # header row (of the stack) and legend strip (of the canvas)
    hs = vcat(hf, fill((1 - hf) / n, n))
    arrow = plot(; framestyle = :none, legend = false, xlims = (0, 1), ylims = (0, 1), ticks = false, NO_MARGINS...)
    panels = [spacer_panel(; text_label = "Forcing"), col1..., arrow, spacer_panel(; text_label = "Observed statistics"), col23...,
              legend_panel(legend_entries)]
    # (the fractions are numbers inside @layout, so the layout is written out and evaluated)
    layout = Base.eval(@__MODULE__, Meta.parse(
        "@layout([[grid($(n + 1), 1, heights = $(repr(hs))){0.30w} d{0.08w} [h2{$(hf)h}; grid($(n), 2)]]; l{$(lf)h}])"))
    fig = plot(panels...; layout = layout,
        size = figsize(width, round(Int, top_block + LEGEND_PX)), left_margin = 50Plots.mm, right_margin = 26Plots.mm, bottom_margin = bottom_margin_mm(n) * Plots.mm,
    )
    arrow_idx = n + 2

    # the boxes and the arrows from the laid-out figure
    Plots.prepare_output(fig)
    g = frame_geometry(fig, n)
    A = g.A
    to_x(x_mm) = (x_mm - A.l) / A.w
    to_y(y_mm) = 1 - (y_mm - A.t) / A.h
    arrow_x = to_x((g.box1.r + g.box2.l) / 2)   # middle of the gap between the boxes
    plot!(fig; annotation = [(arrow_x, to_y(g.head_y), Plots.text("Dynamics", round(Int, ARROW_HEADING_FRAC * HEADING_FONT), :center))],
        subplot = arrow_idx)
    for (label, y_mm) in zip(arrow_labels, g.rows_y)
        y = to_y(y_mm)
        plot!(fig, arrow_x .+ [-0.4, 0.4], [y, y]; color = INK_COLOR, linewidth = lw(2.5), arrow = :closed, label = false, subplot = arrow_idx)
        plot!(fig; annotation = [(arrow_x, y + ARROW_LABEL_GAP_MM / A.h, Plots.text(label, ARROW_LABEL_FONT, :center, :bottom))], subplot = arrow_idx)
    end
    for (j, b) in enumerate((g.box1, g.box2))
        box = (to_x(b.l), (b.t - A.t) / A.h, (b.r - b.l) / A.w, (b.b - b.t) / A.h)   # x, y (from the top), w, h in plot-area units of the arrow panel
        plot!(fig, [NaN], [NaN]; inset = (arrow_idx, bbox(box...)), subplot = length(panels) + j, BOX_ATTRS...)
    end
    fig
end
