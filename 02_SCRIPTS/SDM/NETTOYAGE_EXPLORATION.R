setwd("/Users/mathysdussel/Documents/ETUDES/STAGES/MACROECO/STAGE")

#### Importation des données brutes iNaturalist et GBIF ####

inat_data = read.csv("01_DATA/RAW/SDM/DATA_INAT_BRUTES.csv", stringsAsFactors = FALSE)
gbif_data = read.delim("01_DATA/RAW/SDM/DATA_GBIF_BRUTES.csv",sep = "\t", quote = "", stringsAsFactors = FALSE) 


#### Nettoyage des données sans determinations d'espèce ####


head(inat_data)
nrow(inat_data)
inat_data = inat_data[inat_data$taxon_species_name != "",]
inat_data = inat_data[c("id", 
    "latitude", 
    "longitude", 
    "taxon_family_name", 
    "taxon_genus_name",
    "taxon_species_name", 
    "place_country_name" 
)]

nrow(inat_data)
plot(inat_data$longitude, inat_data$latitude)


head(gbif_data)
gbif_data = gbif_data[c("gbifID", 
    "decimalLatitude", 
    "decimalLongitude", 
    "family",
    "genus" ,
    "species", 
    "countryCode"
)]

nrow(gbif_data)
gbif_data = gbif_data[gbif_data$species != "",]
nrow(gbif_data)
plot(gbif_data$decimalLongitude, gbif_data$decimalLatitude)

head(inat_data)
head(gbif_data)

cat("Nombre d'occurrences iNaturalist : ", nrow(inat_data), "\n")
cat("Nombre d'occurrences GBIF : ", nrow(gbif_data), "\n")
cat("Nombre d'occurrences Total : ", nrow(inat_data) + nrow(gbif_data), "\n")



#### Uniformisation et Fusion des données ####

library(dplyr)
library(sf)
library(data.table)
library(rnaturalearth)
library(rnaturalearthdata)

# uniformiser noms de colonnes

inat_data = inat_data %>% rename(
    family = taxon_family_name,
    genus = taxon_genus_name,
    species = taxon_species_name,
    countryCode = place_country_name,
    lat = latitude,
    lon = longitude
)

head(inat_data)

gbif_data = gbif_data %>% rename(
    id = gbifID,
    lat = decimalLatitude,
    lon = decimalLongitude
)

head(inat_data)
head(gbif_data)

# uniformiser noms de pays

country_code <- c(
    "China" = "CN",
    "Hong Kong" = "HK",
    "Macao" = "MO",
    "Japan" = "JP",
    "Mongolia" = "MN",
    "Russia" = "RU",
    "South Korea" = "KR",
    "Taiwan" = "TW",
    "Vietnam" = "VN"
)
inat_data$countryCode <- country_code[inat_data$countryCode]

sort(unique(inat_data$countryCode))
sort(unique(gbif_data$countryCode))

# ajouter source de données
inat_data$source = "iNaturalist"
gbif_data$source = "GBIF"

# fuson
data_total = rbind(inat_data, gbif_data)

# uniformiser noms despèces identiques
data_total$species[data_total$species == "Alionoctula abramus"] = "Pipistrellus abramus"
data_total$species[data_total$species == "Cnephaeus pachyomus"] = "Eptesicus pachyomus"

# Retirer les doublons (même espèce, même localisation)
data_total$genus <- sub(" .*", "", data_total$species)

key <- paste(
  data_total$species,
  round(data_total$lat, 4),
  round(data_total$lon, 4),
  sep = "|"
)
data_total <- data_total[!duplicated(key), ]

head(data_total)
length(data_total$id)




# Petit plot

library(maps)

plot(NA, xlim = range(data_total$lon, na.rm = TRUE),
     ylim = range(data_total$lat, na.rm = TRUE),
     xlab = "Longitude", ylab = "Latitude", asp = 1)
map("world", fill = TRUE, col = "gray95", border = "gray50", add = TRUE)
points(data_total$lon, data_total$lat,
       pch = 20, cex = 0.5,
       col = ifelse(data_total$source == "GBIF", "blue", "orange"))
legend("bottomleft", legend = c("iNaturalist", "GBIF"),
       col = c("orange", "blue"), pch = 20, bg = "white")






# Garder que les espèces présentes au japon
library(maps)

where_jp <- map.where("world", data_total$lon, data_total$lat)
in_jp <- (!is.na(data_total$countryCode) & data_total$countryCode == "JP") |
  (!is.na(where_jp) & grepl("^Japan", where_jp))

jp_species <- unique(data_total$species[in_jp])
data_jp    <- data_total[data_total$species %in% jp_species, ]

nrow(data_jp)
table(data_jp$species)

# creer csv propres
write.csv(data_jp, "01_DATA/PROCESSED/DATA_SP_JP.csv", row.names = FALSE)

