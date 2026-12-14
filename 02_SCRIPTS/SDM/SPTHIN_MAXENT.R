setwd("/Users/mathysdussel/Documents/ETUDES/STAGES/MACROECO/STAGE")



DATA_SP_JP = read.csv("DONNEES/OCCURENCES/DATA_SP_JP.csv", stringsAsFactors = FALSE)

head(DATA_SP_JP)

#### Thinning des occurences ####

library(GeoThinneR)

thin_results <- thin_points(
  DATA_SP_JP,
  method    = "distance", 
  thin_dist = 10,       
  group_col = "species",
  seed      = 42
)

DATA_THINNED <- largest(thin_results)
names(DATA_THINNED)
table(DATA_THINNED$species)



summary(thin_results)

plot(thin_results)

plot(thin_results, show_original = FALSE)

DATA_THINNED = largest(thin_results)

write.csv(DATA_THINNED, "DONNEES/OCCURENCES/DATA_SP_JP_THINNED.csv", row.names = FALSE)






#### Cargement des variables bioclimatiques et d'élévation (WorldClim) ####

library(geodata)
library(terra)

dir.create("DONNEES/RASTERS/GEODATA", recursive = TRUE, showWarnings = FALSE)

r_clim <- worldclim_global(var = "bio", res = 5, path = "DONNEES/RASTERS/GEODATA")

r_elev <- elevation_global(res = 5, path = "DONNEES/RASTERS/GEODATA")

asia_ext <- ext(100, 155, 15, 58)
env_asia <- c(crop(r_clim, asia_ext), crop(r_elev, asia_ext))

plot(env_asia$wc2.1_5m_bio_1)

r_clim_asia <- crop(r_clim, asia_ext)
r_elev_asia <- crop(r_elev, asia_ext)

env_asia <- c(r_clim_asia, r_elev_asia)




library(usdm)

# Controles géo du raster
print(crs(env_asia, describe = TRUE)$name) # WGS 84
print(res(env_asia)) # 0.08333333 = 5 minutes
print(ext(env_asia)) # emprise géo
print(names(env_asia))


set.seed(42)
# Tirer aleatoirement 10000 points evaluer collinearité des variables
bg_sample <- spatSample(
  env_asia,
  size   = 10000,
  method = "random",
  na.rm  = TRUE,
  as.df  = TRUE
)

vif_res <- vifstep(bg_sample, th = 10) # Calcul VIF pour chaque variables
print(vif_res)


env_vif   <- env_asia[[vif_res@results$Variables]]

dir.create("DONNEES/RASTERS/PROCESSED", recursive = TRUE, showWarnings = FALSE)
writeRaster(env_vif, "DONNEES/RASTERS/PROCESSED/ENV_ASIA_5M_VIF10.tif", overwrite = TRUE)

names(DATA_THINNED)


# Extraire les variables retenues aux points d'occurrence
occ_vals <- terra::extract(env_vif, DATA_THINNED[, c("lon", "lat")], ID = FALSE)
occ_env  <- cbind(DATA_THINNED, occ_vals)

# Retirer les éventuels points tombant hors raster (NA)
occ_clean <- occ_env[complete.cases(occ_vals), ]

# Effectif par espèce après amincissement et nettoyage
sort(table(occ_clean$species), decreasing = TRUE)




set.seed(42)
bg_pts <- spatSample(
  env_vif,
  size   = 10000,
  method = "random",
  na.rm  = TRUE,
  xy     = TRUE,
  as.df  = TRUE
)











library(maxnet)

# 1. Choisir l'espèce avec le plus d'occurrences propres
sp_counts <- sort(table(occ_clean$species), decreasing = TRUE)
print(sp_counts)
sp_target <- names(sp_counts)[1]

# 2. Préparer présences (1) et background (0) sur les variables retenues
pred_cols <- names(env_vif)

pres_df <- occ_clean[occ_clean$species == sp_target, pred_cols, drop = FALSE]
bg_df   <- bg_pts[, pred_cols, drop = FALSE]

x_train <- rbind(pres_df, bg_df)
p_vec   <- c(rep(1, nrow(pres_df)), rep(0, nrow(bg_df)))

# 3. Ajuster MaxEnt
mx_mod <- maxnet(p = p_vec, data = x_train)

# 4. Courbes de réponse et prédiction spatiale
plot(mx_mod, type = "cloglog")
pred_map <- terra::predict(env_vif, mx_mod, type = "cloglog", na.rm = TRUE)
plot(pred_map, main = paste("MaxEnt (cloglog) -", sp_target))
