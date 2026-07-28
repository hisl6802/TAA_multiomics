suppressPackageStartupMessages({
  library(DESeq2)
  library(RColorBrewer)
  library(gplots)
  library(tidyverse)
  library(readr)
  library(stringr)
  library(dplyr)
  library(mixOmics)
  library(ReactomePA)
  library(clusterProfiler)
  library(org.Hs.eg.db)
  library(mygene)
  library(cli)
})

Sys.setenv("VROOM_CONNECTION_SIZE" = 5242880) 
source("/Users/bradyhislop/Downloads/Train_test_size_grades/MixOmics_splsda.R")

metab_trans <- read_csv("/Users/bradyhislop/Downloads/Train_test_size_grades/Train/Proteins_train.csv")
mt_ <- metab_trans %>%
  filter(Surgery=="Aneurysm")
mt_ <- mt_ %>%
filter(IntermediateGrades %in% c("MS","MN"))
mt_metadata <- mt_[,1:8]
mt_ <- mt_[,9:dim(mt_)[2]]
X_all <- mt_
y <- mt_metadata$IntermediateGrades

# Small, sane grid for quick tuning (adjust to your scale)
grid_keepX <- seq(5,195,by=5)

#setting seeds
set.seed(123)
seeds <- sample.int(1e6, 50)

cli_progress_bar(total = length(seeds))
feature_log <- list()
models_list <- list()
count <-0
for (seed in seeds) {
  if (count > 0) {    # code runs if condition is TRUEs_update()
    cli_progress_update()
  }
  
  #first we ask for the modeling to occur using the sPLS-DA framework
  result <- splsda_tuning(X_all = X_all,y, seed, grid_keepX, ncomp=2,5,3)
  models_list <- c(models_list,result$fit_all)
  #### getting out the unique features that the model selects.
  comp1_features <- row.names(selectVar(result$fit_all, comp=1)$value) 
  comp2_features <- row.names(selectVar(result$fit_all, comp=2)$value)
  model_features <- unique(c(comp1_features, comp2_features))
  
  #capture all of the features that have been selected by the model
  feature_log[[length(feature_log) + 1]] <- list(model_features)
  #update the progress of the simulations
  count <- count + 1
}
cli_progress_done()

fullList <- unlist(feature_log)
analytes_inModels <- as.data.frame(as.data.frame(table(fullList),recursive=FALSE))
write.csv(analytes_inModels,"/Users/bradyhislop/Downloads/Train_test_size_grades/Train/protein_features_awb.csv",row.names=FALSE)