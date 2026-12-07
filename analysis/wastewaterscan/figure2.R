# Render the six-panel WastewaterSCAN comparison in Figure 2.
args <- commandArgs(trailingOnly = TRUE)
if (length(args) > 3L) {
  stop("Usage: Rscript analysis/wastewaterscan/figure2.R [summaries-dir] [geography-dir] [output-dir]",
       call. = FALSE)
}
summary_dir <- if (length(args) >= 1L) args[[1]] else file.path("output", "figure2-summaries")
geography_dir <- if (length(args) >= 2L) args[[2]] else file.path("data", "raw", "wastewaterscan", "geography")
output_dir <- if (length(args) == 3L) args[[3]] else file.path("output", "figure2")

packages <- c("ggplot2", "sf", "jsonlite", "scales", "digest")
missing_packages <- packages[!vapply(packages, requireNamespace, logical(1), quietly = TRUE)]
if (length(missing_packages)) {
  stop("Restore the R environment. Missing packages: ", paste(missing_packages, collapse = ", "), call. = FALSE)
}
inputs <- c(
  manifest = file.path(summary_dir, "manifest.json"),
  trajectories = file.path(summary_dir, "trajectories.tsv"),
  quarters = file.path(summary_dir, "state_quarter_summaries.tsv"),
  correlations = file.path(summary_dir, "pairwise_summary.tsv"),
  states = file.path(geography_dir, "us_states_insets.gpkg")
)
missing_inputs <- inputs[!file.exists(inputs)]
if (length(missing_inputs)) {
  stop("Set up the Figure 2 inputs in the README. Missing files: ",
       paste(missing_inputs, collapse = ", "), call. = FALSE)
}

manifest <- jsonlite::read_json(inputs[["manifest"]], simplifyVector = TRUE)
stopifnot(identical(manifest$map_signal, "Metagenomics RPKMF"), identical(manifest$pooling_variant, "state"))
viruses <- manifest$viruses
stopifnot(length(viruses) == 6L, !anyDuplicated(viruses))
curves <- read.delim(inputs[["trajectories"]], stringsAsFactors = FALSE)
curves$date <- as.Date(curves$date)
quarter_data <- read.delim(inputs[["quarters"]], stringsAsFactors = FALSE)
quarter_data$supported <- tolower(as.character(quarter_data$supported)) == "true"
quarters <- manifest$quarters
stopifnot(nrow(quarters) == 3L)
quarters$start <- as.Date(quarters$start)
quarters$end <- as.Date(quarters$end)
correlations <- read.delim(inputs[["correlations"]], stringsAsFactors = FALSE)
stopifnot(nrow(correlations) == 36L)

states <- sf::st_read(inputs[["states"]], quiet = TRUE)
stopifnot(all(quarter_data$state %in% states$NAME))

WIDTH_MM <- 250
HEIGHT_MM <- 270
ROWS <- 3L
INSET_WIDTH <- 40
INSET_HEIGHT <- 13
TRAJECTORY_Y <- .70
TRAJECTORY_HEIGHT <- .60
MAP_Y <- .195
MAP_HEIGHT <- .35
CONNECTOR_Y <- .365
CONNECTOR_TAIL <- .33
metric <- "fraction_above_one"
colors <- c("Clinical" = "#555555", "Metagenomics detections" = "#0072B2",
            "Metagenomics RPKMF" = "#D55E00", "Quantitative ddPCR" = "#009E73")
curve_labels <- c("Clinical" = "Clinical", "Metagenomics detections" = "detections",
                  "Metagenomics RPKMF" = "detections + RPKMF", "Quantitative ddPCR" = "RT-dPCR")
fraction_palette <- scales::div_gradient_pal(low = "#2166AC", mid = "#FAFAFA", high = "#B2182B")(
  seq(0, 1, length.out = 256))
boundary_records <- list()
inset_records <- list()
inset_values <- list()

panel_geometry <- function() {
  legend_space <- 20
  height <- HEIGHT_MM - 3 - legend_space
  list(height_mm = height, center_y = (legend_space + height / 2) / HEIGHT_MM)
}

correlation_tile <- function(virus) {
  methods <- c("Metagenomics detections", "Metagenomics RPKMF")
  labels <- unname(curve_labels[methods])
  references <- c("Quantitative ddPCR", "Clinical")
  column_labels <- unname(curve_labels[references])
  x <- c(.655, .90)
  children <- list(
    grid::rectGrob(gp = grid::gpar(fill = "white", col = NA)),
    grid::textGrob("r =", x = .025, y = .80, just = "left", gp = grid::gpar(fontsize = 6.2))
  )
  for (column in seq_along(references)) {
    children <- c(children, list(grid::textGrob(column_labels[column], x = x[column], y = .80,
      gp = grid::gpar(fontsize = 6.2, col = colors[references[column]]))))
  }
  for (row in seq_along(methods)) {
    y <- c(.49, .18)[row]
    children <- c(children, list(grid::textGrob(labels[row], x = .025, y = y, just = "left",
      gp = grid::gpar(fontsize = 6.2, col = colors[methods[row]]))))
    for (column in seq_along(references)) {
      comparison <- correlations[correlations$virus == virus & correlations$method_a == methods[row] &
                                   correlations$method_b == references[column], ]
      stopifnot(nrow(comparison) == 1L, is.finite(comparison$zero_r_median))
      value <- comparison$zero_r_median
      label <- sprintf("%.2f", value)
      children <- c(children, list(grid::textGrob(label, x = x[column], y = y,
        gp = grid::gpar(fontsize = 6.7, col = "#222222"))))
      inset_values[[length(inset_values) + 1L]] <<- data.frame(
        virus = virus, row = labels[row], column = column_labels[column], r_median = value,
        r_lower95 = comparison$zero_r_lower95, r_upper95 = comparison$zero_r_upper95, label = label)
    }
  }
  grid::grobTree(children = do.call(grid::gList, children))
}

add_correlation_inset <- function(p,virus) {
 # Each position is chosen for the virus's clear upper region. Reserve enough
 # physical space to keep the complete inset above every 95% trajectory band.
 preferred_left <- c("Influenza A"=.655,"HMPV"=.655,"EV-D68"=.035,"RSV"=.40,"Influenza B"=.655,"SARS-CoV-2"=.38)
 g <- ggplot2::ggplotGrob(p);panel <- g$layout[g$layout$name=="panel",]
 fixed_width <- sum(g$widths[seq_len(panel$l-1)])+sum(g$widths[seq.int(panel$r+1,length(g$widths))])
 fixed_height <- sum(g$heights[seq_len(panel$t-1)])+sum(g$heights[seq.int(panel$b+1,length(g$heights))])
 panel_width <- WIDTH_MM*.99/2-grid::convertWidth(fixed_width,"mm",valueOnly=TRUE)
 panel_height <- panel_geometry()$height_mm/ROWS*TRAJECTORY_HEIGHT-grid::convertHeight(fixed_height,"mm",valueOnly=TRUE)
 width <- INSET_WIDTH/panel_width;height <- INSET_HEIGHT/panel_height;gap <- 1/panel_height
 stopifnot(height+gap+.03<1)
 built <- ggplot2::ggplot_build(p)$layout$panel_params[[1]]
 x_range <- built$x.range;y_range <- built$y.range
 left <- unname(preferred_left[virus]);right <- left+width
 if(right>.98) {right <- .98;left <- right-width}
 x0 <- x_range[1]+left*diff(x_range);x1 <- x_range[1]+right*diff(x_range)
 d <- curves[curves$virus==virus & as.numeric(curves$date)>=x0-1 & as.numeric(curves$date)<=x1+1,]
 upper <- max(d$R_upper95)
 span <- max(diff(y_range),(upper-y_range[1])/(1-.03-height-gap))
 y_top <- y_range[1]+span
 bottom <- y_range[1]+(1-.03-height)*span;top <- y_range[1]+.97*span
 clearance <- (bottom-upper)/span*panel_height
 stopifnot(clearance>=1-1e-8)
 inset_records[[length(inset_records)+1]] <<- data.frame(virus=virus,x_fraction=left,width_mm=INSET_WIDTH,height_mm=INSET_HEIGHT,
  start_date=as.character(as.Date(x0,origin="1970-01-01")),end_date=as.character(as.Date(x1,origin="1970-01-01")),
  y_min=bottom,y_max=top,original_y_max=y_range[2],new_y_max=y_top,
  clearance_above_upper95_mm=clearance,plot_panel_height_mm=panel_height)
 p+ggplot2::coord_cartesian(xlim=as.Date(c(manifest$plot_start,manifest$plot_end)),ylim=c(y_range[1],y_top),expand=FALSE)+
  ggplot2::annotation_custom(correlation_tile(virus),xmin=as.Date(x0,origin="1970-01-01"),
   xmax=as.Date(x1,origin="1970-01-01"),ymin=bottom,ymax=top)
}

trajectory <- function(virus) {
 d <- curves[curves$virus==virus,];stopifnot(length(unique(d$signal))==4)
 p <- ggplot2::ggplot(d,ggplot2::aes(date,color=signal,fill=signal,group=signal))
 p <- p+ggplot2::geom_vline(xintercept=c(quarters$start,tail(quarters$end,1)),color="grey50",linewidth=.20)+
  ggplot2::geom_hline(yintercept=1,color="grey45",linetype="dashed",linewidth=.3)+
  ggplot2::geom_ribbon(ggplot2::aes(ymin=R_lower95,ymax=R_upper95),alpha=.11,colour=NA,linewidth=0,show.legend=FALSE)+
  ggplot2::geom_line(ggplot2::aes(y=R_median),linewidth=.5)+
  ggplot2::scale_color_manual(values=colors)+ggplot2::scale_fill_manual(values=colors)+
  ggplot2::scale_x_date(date_breaks="3 months",date_labels="%b\n%Y",expand=ggplot2::expansion(mult=0))+
  ggplot2::scale_y_continuous(breaks=scales::breaks_pretty(n=3))+
  ggplot2::coord_cartesian(xlim=as.Date(c(manifest$plot_start,manifest$plot_end)))+
  ggplot2::labs(x=NULL,y=paste(if(virus=="EV-D68") "EV D68" else virus,"R(t)"))+
  ggplot2::theme_light(base_size=9)+ggplot2::theme(legend.position="none",panel.grid.minor=ggplot2::element_blank(),
    panel.grid.major=ggplot2::element_line(color="grey89",linewidth=.25),axis.text=ggplot2::element_text(size=7,color="black"),
    axis.title.y=ggplot2::element_text(size=if(virus=="SARS-CoV-2") 8 else 9,color="black",margin=ggplot2::margin(r=2)),
    plot.margin=ggplot2::margin(10,3,0,3))
 add_correlation_inset(p, virus)
}

map_plot <- function(virus, quarter) {
  data <- quarter_data[quarter_data$virus == virus & quarter_data$quarter == quarter, ]
  stopifnot(!anyDuplicated(data$state))
  data$fraction_mean[!data$supported] <- NA_real_
  polygons <- states
  polygons$value <- data$fraction_mean[match(polygons$NAME, data$state)]
  ggplot2::ggplot(polygons) +
    ggplot2::geom_sf(ggplot2::aes(fill = value), colour = "white", linewidth = .15) +
    ggplot2::coord_sf(datum = NA, expand = FALSE) +
    ggplot2::labs(x = NULL, y = NULL) +
    ggplot2::theme_void(base_size = 11) +
    ggplot2::theme(plot.title.position = "plot", legend.position = "right",
      panel.background = ggplot2::element_rect(fill = "#eef5f7", colour = NA),
      plot.background = ggplot2::element_rect(fill = "white", colour = NA)) +
    ggplot2::scale_fill_gradient2(low = "#2166AC", mid = "#FAFAFA", high = "#B2182B", midpoint = .5,
      limits = c(0, 1), na.value = "#BDBDBD", guide = "none") +
    ggplot2::theme(plot.margin = ggplot2::margin(0, 1, 0, 1),
      panel.background = ggplot2::element_rect(fill = "white", colour = NA))
}

map_grob <- function(virus, quarter) {
 g <- ggplot2::ggplotGrob(map_plot(virus, quarter))
 panel <- g$layout[g$layout$name=="panel",]
 # Empty sf-axis grobs can retain null spacing even under theme_void().
 # Keep the map panel and its fixed aspect ratio to use the full map slot.
 g[seq.int(panel$t,panel$b),seq.int(panel$l,panel$r)]
}

axis_label_foreground <- function(g) {
 # Redraw only the original x-axis labels over small white backgrounds so
 # the boundary lines pass behind dates rather than through their glyphs.
 mask <- function(x) {
  if(inherits(x,"text")) {
   gp <- x$gp;gp$fill <- "white";gp$col <- NA
   boxes <- lapply(seq_along(x$label),function(i) grid::rectGrob(
    x=x$x[if(length(x$x)==1) 1 else i],y=x$y[if(length(x$y)==1) 1 else i],
    width=grid::stringWidth(x$label[i])+grid::unit(.5,"mm"),
    height=grid::stringHeight(x$label[i])+grid::unit(.4,"mm"),
    just=c(x$hjust,x$vjust),gp=gp))
   return(grid::grobTree(children=do.call(grid::gList,c(boxes,list(x)))))
  }
  if(!is.null(x$grobs)) x$grobs <- lapply(x$grobs,mask)
  if(!is.null(x$children)) x$children <- do.call(grid::gList,lapply(x$children,mask))
  x
 }
 foreground <- g
 foreground$grobs <- lapply(seq_along(g$grobs),function(i) if(g$layout$name[i]=="axis-b") mask(g$grobs[[i]]) else grid::nullGrob())
 foreground
}

virus_panel <- function(virus, index) {
 g <- ggplot2::ggplotGrob(trajectory(virus));panel <- g$layout[g$layout$name=="panel",]
 # Convert the actual ggplot panel margins to physical positions, so the lines
 # start exactly at the lower plotting edge and the relevant calendar dates.
 slot_width_mm <- WIDTH_MM*.99/2;slot_height_mm <- panel_geometry()$height_mm/ROWS
 left <- grid::convertWidth(sum(g$widths[seq_len(panel$l-1)]),"mm",valueOnly=TRUE)/slot_width_mm
 right <- 1-grid::convertWidth(sum(g$widths[seq.int(panel$r+1,length(g$widths))]),"mm",valueOnly=TRUE)/slot_width_mm
 bottom <- grid::convertHeight(sum(g$heights[seq.int(panel$b+1,length(g$heights))]),"mm",valueOnly=TRUE)
 source_y <- TRAJECTORY_Y-TRAJECTORY_HEIGHT/2+bottom/slot_height_mm
 date_x <- function(date) left+as.numeric(as.Date(date)-as.Date(manifest$plot_start))/as.numeric(as.Date(manifest$plot_end)-as.Date(manifest$plot_start))*(right-left)
 children <- list(grid::grobTree(g,vp=grid::viewport(x=.5,y=TRAJECTORY_Y,width=1,height=TRAJECTORY_HEIGHT)),
   grid::textGrob(LETTERS[index],x=.004,y=.99,just=c("left","top"),gp=grid::gpar(fontface="bold",fontsize=12)))
 map_left <- .035
 map_right <- .995;map_width <- (map_right-map_left)/3
 for(j in seq_len(nrow(quarters))) {
  target <- map_left+(j-.5)*map_width
  children <- c(children,list(grid::grobTree(map_grob(virus, quarters$key[j]),
    vp=grid::viewport(x=target,y=MAP_Y,width=map_width,height=MAP_HEIGHT))))
 }
 boundary_dates <- c(quarters$start,tail(quarters$end,1))
 for(j in seq_along(boundary_dates)) {
  source_x <- date_x(boundary_dates[j]);target_x <- map_left+(j-1)*map_width
  children <- c(children,list(grid::linesGrob(x=c(source_x,target_x,target_x),y=c(source_y,CONNECTOR_Y,CONNECTOR_TAIL),
    gp=grid::gpar(col="black",lwd=.45,lineend="butt"))))
  boundary_records[[length(boundary_records)+1]] <<- data.frame(virus=virus,metric=metric,
    date=as.character(boundary_dates[j]),source_x=source_x,source_y=source_y,target_x=target_x,target_y=CONNECTOR_Y,tail_y=CONNECTOR_TAIL)
 }
 children <- c(children,list(grid::grobTree(axis_label_foreground(g),vp=grid::viewport(x=.5,y=TRAJECTORY_Y,width=1,height=TRAJECTORY_HEIGHT))))
 grid::grobTree(children=do.call(grid::gList,children))
}

shared_legend <- function() {
  title <- paste0("Fraction of days with R(t) > 1 (", curve_labels[["Metagenomics RPKMF"]], ")")
  font <- grid::gpar(fontsize=7.2)
  order <- c("Metagenomics detections", "Metagenomics RPKMF", "Quantitative ddPCR", "Clinical")
  key_x <- c(57, 93, 141, 170)
  line_y <- grid::unit(16, "mm")
  title_width <- grid::convertWidth(grid::grobWidth(grid::textGrob(title,gp=font)),"mm",valueOnly=TRUE)
  bar_width <- 44;gap <- 3;start <- (WIDTH_MM-title_width-gap-bar_width)/2
  bar_left <- start+title_width+gap;bar_y <- grid::unit(7.5,"mm")
  return(grid::grobTree(
   grid::segmentsGrob(x0 = grid::unit(key_x, "mm"), x1 = grid::unit(key_x + 5, "mm"),
     y0 = line_y, y1 = line_y, gp = grid::gpar(col = unname(colors[order]), lwd = 1.5)),
   grid::textGrob(unname(curve_labels[order]), x = grid::unit(key_x + 6, "mm"),
     y = line_y, just = "left", gp = font),
   grid::textGrob(title,x=grid::unit(start,"mm"),y=bar_y,just="left",gp=font),
   grid::rasterGrob(as.raster(matrix(fraction_palette,nrow=1)),x=grid::unit(bar_left+bar_width/2,"mm"),
    y=bar_y,width=grid::unit(bar_width,"mm"),height=grid::unit(1.6,"mm"),interpolate=FALSE),
   grid::segmentsGrob(x0=grid::unit(bar_left+c(0,.5,1)*bar_width,"mm"),x1=grid::unit(bar_left+c(0,.5,1)*bar_width,"mm"),
    y0=bar_y-grid::unit(.8,"mm"),y1=bar_y-grid::unit(1.3,"mm"),gp=grid::gpar(col="grey35",lwd=.4)),
   grid::textGrob(c("0%","50%","100%"),x=grid::unit(bar_left+c(0,.5,1)*bar_width,"mm"),
    y=bar_y-grid::unit(2.4,"mm"),gp=grid::gpar(fontsize=6.2))))
}

# Use a null PDF device for physical text and panel measurements.
grDevices::pdf(file = NULL, width = WIDTH_MM / 25.4, height = HEIGHT_MM / 25.4)
geometry <- panel_geometry()
panels <- lapply(seq_along(viruses), function(i) {
  content <- virus_panel(viruses[i], i)
  grid::grobTree(content, vp = grid::viewport(x = if (i %% 2 == 1) .25 else .75,
    y = 1 - (ceiling(i / 2) - .5) / ROWS, width = .5, height = 1 / ROWS, clip = "on"))
})
figure <- grid::grobTree(grid::rectGrob(gp = grid::gpar(fill = "white", col = NA)), shared_legend(),
  grid::grobTree(children = do.call(grid::gList, panels), vp = grid::viewport(x = .5,
    y = geometry$center_y, width = .99, height = geometry$height_mm / HEIGHT_MM)))
invisible(grDevices::dev.off())

dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)
if (!dir.exists(output_dir)) stop("Cannot create output directory: ", output_dir, call. = FALSE)
stem <- file.path(output_dir, "wastewaterscan_quarterly_rpkmf_correlations")
pdf_temp <- tempfile(pattern = "figure2-", tmpdir = output_dir, fileext = ".pdf")
ggplot2::ggsave(pdf_temp, figure, width = WIDTH_MM, height = HEIGHT_MM, units = "mm",
  device = grDevices::pdf, useDingbats = FALSE, bg = "white")
if (!file.rename(pdf_temp, paste0(stem, ".pdf"))) stop("Could not install completed PDF: ", stem)
ggplot2::ggsave(paste0(stem, ".png"), figure, width = WIDTH_MM, height = HEIGHT_MM,
  units = "mm", dpi = 350, bg = "white")
write_audit <- function(records, filename) {
  write.table(do.call(rbind, records), file.path(output_dir, filename),
    sep = "\t", quote = FALSE, row.names = FALSE)
}
write_audit(boundary_records, "quarter_boundaries.tsv")
write_audit(inset_records, "inset_placements.tsv")
write_audit(inset_values, "inset_values.tsv")
jsonlite::write_json(list(
  inputs = lapply(inputs, function(path) list(file = basename(path), sha256 = digest::digest(path, algo = "sha256", file = TRUE))),
  map_signal = manifest$map_signal, pooling_variant = manifest$pooling_variant,
  generation_interval_scenario = manifest$generation_interval_scenario,
  correlation_summary = "Posterior median zero-lag Pearson correlation", viruses = viruses,
  plot_start = manifest$plot_start, plot_end = manifest$plot_end
), file.path(output_dir, "provenance.json"), auto_unbox = TRUE, pretty = TRUE)
message("Wrote Figure 2 and audit tables to ", normalizePath(output_dir))
