#set working directory
setwd("C:/Users/PC/Desktop/Final Year Project/Data/Excel sheets/reprojected")
getwd()
dir()
#activate libraries
library(PrevMap)
library(mgcv)
library(ggplot2)
library(splines)
library(ggcorrplot)
library(gridExtra)
library(raster)
library(geoR)
library(rgdal)
library(sf)
library(exactextractr)
wks <- read.csv("outcome_converted.csv")
alcohol<-read.csv("alcohol.csv")
education<-read.csv("Education.csv")
employment<-read.csv("employment.csv")
marital<-read.csv("marital.csv")
media<-read.csv("media.csv")
wealth<-read.csv("wealth.csv")
kenya<-st_read("Counties (2).shp")
prev<-raster("PV_prev.tiff")
# Testing for residual spatial correlation
# using the variogram
#physical violence
check.corr <- spat.corr.diagnostic(Pf ~1,
                                   units.m = ~ Ex,
                                   coords = ~X+Y,
                                   likelihood = "Binomial",
                                   n.sim = 10000,
                                   plot.results=TRUE,
                                   lse.variogram = TRUE, 
                                   kappa =0.5,
                                   which.test = "variogram",
                                   data=wks)
# Obtain starting values for the regression coefficients
glm.fit <- 
  glm(cbind(Pf,Ex-Pf) ~ 1,
      family=binomial,data=wks)

summary(glm.fit)

# Monte Carlo maximum likelihood estimation

# Parameters of the importance sampling distribution
par0 <- c(coef(glm.fit),0.1126889,295057.6,0.02007121)

# Number of covariates
p <- length(coef(glm.fit))

fit.MCML <- list()
fit.MCML$log.lik <- Inf
done <- FALSE

# Monte Calo maximum likelihood estimation

# Control parameters of the Monte Carlo algorithm
control.mcmc <- control.mcmc.MCML(n.sim=11000,burnin=1000,
                                  thin=10)

# Fitting of the model
fit.MCML <- 
  binomial.logistic.MCML(Pf ~1,
                         par0=par0,
                         start.cov.pars = c(par0[p+2],par0[p+3]/par0[p+1]),
                         coords=~X+Y,
                         units.m=~Ex,
                         control.mcmc = control.mcmc,
                         kappa=0.5,method="nlminb",
                         data=wks)

save(fit.MCML,file="wks_2020_fit.RData")

summary (fit.MCML)

load( file="fit.MCML.rdata")




# Loading of the prediction grid ("grid.pred")

grid.pred <- read.csv("pred_grid_6km.csv")
plot(grid.pred)

# Control parameters of the Monte Carlo Markov chain
control.mcmc <- control.mcmc.MCML(n.sim=11000,
                                  burnin=1000,
                                  thin=10)

# Spatial prediction of prevalence over the prediction locations
pred.MCML <- spatial.pred.binomial.MCML(fit.MCML,grid.pred=grid.pred,
                             control.mcmc = control.mcmc,
                             predictors = NULL,
                             thresholds = NULL)

# Map of the predicted prevalence 
plot(pred.MCML,type="prevalence",summary="predictions")

write.csv(predictions,"pred.csv")

#accuracy assessment
library(ggplot2)
observed<-st_read("county_average.shp")
predicted<-st_read("County_prediction.shp")
observed_values<-observed$Physical.V
predicted_values<-predicted$X_mean
correlation <- cor(observed_values, predicted_values)
rsquared <- correlation^2

df<-data.frame(observed=observed_values,
               predicted=predicted_values)

# Create scatter plot
ggplot(df, aes(x = observed_values, y = predicted_values)) +
  geom_point() + 
  geom_smooth(method = "lm", 
              se = FALSE, color = "red")+# Add points
  labs(x = "Observed", 
       y = "Predicted", 
       title = "Scatter Plot of Observed and Predicted Mean IPV Per county")+
  theme(plot.title = element_text(hjust = 0.5))

