options(error = function() traceback(2))

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 2) {
  stop("Usage: Rscript TadaridaC_cli.R <ta_dir> <classifier.learner>")
}

tadir <- args[1]
ClassifFile <- args[2]

TC <- FALSE
HPF <- 0
ProbDetail <- TRUE
Version <- 3

if (!file.exists(ClassifFile)) {
  stop(paste("Classifier file not found:", ClassifFile))
}

library(randomForest)
library(data.table)

load(ClassifFile)

if (dir.exists(tadir)) {
  obslist <- list.files(tadir, pattern = "\\.ta$", full.names = TRUE, recursive = FALSE)
  if (length(obslist) == 0) {
    cat("no .ta files to process\n")
    quit(save = "no", status = 0)
  }

  my.data <- list()
  for (i in seq_along(obslist)) {
    dt_i <- fread(obslist[[i]], sep = "\t", data.table = FALSE)
    if (nrow(dt_i) > 0) {
      my.data[[length(my.data) + 1]] <- dt_i
    }
  }
  if (length(my.data) == 0) {
    cat("all .ta files are empty\n")
    quit(save = "no", status = 0)
  }
  CTP <- as.data.frame(rbindlist(my.data, fill = TRUE))
} else {
  CTP <- fread(tadir, data.table = FALSE)
}

if ("FreqMP" %in% names(CTP)) {
  CTP <- subset(CTP, !is.na(CTP$FreqMP) & CTP$FreqMP > HPF)
}

required_cols <- row.names(ClassifEspA$importance)
missing_cols <- setdiff(required_cols, names(CTP))
if (length(missing_cols) > 0) {
  stop(paste("Missing required columns in .ta:", paste(head(missing_cols, 10), collapse = ", ")))
}

CTP0 <- subset(CTP, select = required_cols)
ProbEsp0 <- predict(ClassifEspA, CTP0, type = "prob", norm.votes = TRUE)
ProbEsp <- cbind(CTP[, 1:min(12, ncol(CTP))], ProbEsp0)

if (ProbDetail) {
  out_detail <- file.path(tadir, paste0("ProbDetail_", Sys.Date(), ".csv"))
  fwrite(ProbEsp, out_detail, sep = ";")
  cat("Saved ProbDetail:", out_detail, "\n")
}


sp_prob_cols <- colnames(ProbEsp0)

j <- 0
IdTot <- NULL
while (nrow(ProbEsp) > 0) {
  j <- j + 1

  MaxparFich <- aggregate(
    ProbEsp[, sp_prob_cols, drop = FALSE],
    by = list(Filename = ProbEsp$Filename),
    FUN = max,
    na.rm = TRUE
  )

  SpMax <- max.col(MaxparFich[, sp_prob_cols, drop = FALSE], ties.method = "first")
  SpMax2 <- data.frame(
    Filename = as.character(MaxparFich$Filename),
    Id = sp_prob_cols[SpMax],
    numsp = SpMax,
    stringsAsFactors = FALSE
  )

  ProbEsp2 <- merge(ProbEsp, SpMax2, by = "Filename")
  ProbEspDom0 <- data.frame()
  for (i in seq_along(sp_prob_cols)) {
    sp_name <- sp_prob_cols[i]
    subtemp <- ProbEsp2[ProbEsp2$numsp == i, , drop = FALSE]
    if (nrow(subtemp) > 0) {
      subtemp$PED <- subtemp[[sp_name]]
      ProbEspDom0 <- rbind(ProbEspDom0, subtemp)
    }
  }

  if (nrow(ProbEspDom0) == 0) break

  ProbEspN1 <- ProbEspDom0[!is.na(ProbEspDom0$PED) & ProbEspDom0$PED >= 0.02, , drop = FALSE]
  if (nrow(ProbEspN1) > 0) {
    MaxparFichN1 <- aggregate(
      ProbEspN1[, sp_prob_cols, drop = FALSE],
      by = list(Group.1 = ProbEspN1$Filename),
      FUN = max,
      na.rm = TRUE
    )

    FreqMed1 <- aggregate(
      (ProbEspN1$Fmin + ProbEspN1$BW / 2),
      by = list(Group.1 = ProbEspN1$Filename),
      FUN = function(x) floor(quantile(x, 0.5, na.rm = TRUE))
    )

    TDeb1 <- aggregate(
      ProbEspN1$StTime,
      by = list(Group.1 = ProbEspN1$Filename),
      FUN = function(x) floor(min(x / 100, na.rm = TRUE)) / 10
    )

    TFin1 <- aggregate(
      ProbEspN1$StTime,
      by = list(Group.1 = ProbEspN1$Filename),
      FUN = function(x) ceiling(max(x / 100, na.rm = TRUE)) / 10
    )

    IdTemp <- cbind(
      MaxparFichN1,
      FreqM = FreqMed1$x,
      Tstart = TDeb1$x,
      Tend = TFin1$x,
      Order = paste0("N", j)
    )
    IdTot <- if (is.null(IdTot)) IdTemp else rbind(IdTot, IdTemp)
  }

  ProbEsp <- ProbEspDom0[is.na(ProbEspDom0$PED) | ProbEspDom0$PED < 0.02, , drop = FALSE]
  ProbEsp$numsp <- NULL
  ProbEsp$Id <- NULL
  ProbEsp$PED <- NULL
}


if (!is.null(IdTot) && nrow(IdTot) > 0) {
  ver_d <- if ("Version" %in% names(CTP) && length(CTP$Version) > 0) CTP$Version[1] else NA
  IdTot2 <- cbind(IdTot, VersionD = ver_d, VersionC = Version)

  if (TC) {
    groups <- unique(as.character(IdTot2$Group.1))
    for (grp in groups) {
      stem <- sub("\\.[^.]+$", "", grp)
      out_tc <- file.path(tadir, paste0(stem, ".tc"))
      write.csv(subset(IdTot2, as.character(IdTot2$Group.1) == grp), out_tc, row.names = FALSE)
    }
    cat("Wrote .tc files in:", tadir, "\n")
  } else {
    sp_cols <- intersect(names(IdTot2), levels(ClassifEspA$y))
    if (length(sp_cols) > 0) {
      IdSp <- IdTot2[, sp_cols, drop = FALSE]
      IdTot2$Espece <- sp_cols[apply(IdSp, MARGIN = 1, FUN = function(x) which.max(x))]
      IdTot2$Score <- apply(IdSp, MARGIN = 1, FUN = max)
    }
    IdTot2 <- IdTot2[order(as.character(IdTot2$Group.1)), ]
    out_csv <- paste0(dirname(normalizePath(tadir)), "_IdTot.csv")
    fwrite(IdTot2, out_csv, sep = ";")
    cat("Saved summary CSV:", out_csv, "\n")
  }
} else {
  cat("No DSE group met PED >= 0.02 threshold.\n")
}
