# Run in the project directory after diagnostics.py. Base R only.
cells <- read.csv("outputs/count_cells.csv")
e <- cells$Exposure
k <- cells$ClaimNb
w <- cells$weight
rate <- sum(k*w)/sum(e*w)
lp <- sum(w*dpois(k,rate*e,log=TRUE))
nb <- optim(c(log(rate),-1),function(z) {
  -sum(w*dnbinom(k,size=exp(z[2]),mu=e*exp(z[1]),log=TRUE))
},control=list(reltol=1e-13))
stopifnot(nb$convergence==0)
lr <- 2*(-nb$value-lp)
count <- data.frame(family=c("Poisson","Negative binomial"), annual_rate=c(rate,exp(nb$par[1])),
                    alpha=c(0,exp(-nb$par[2])),loglik=c(lp,-nb$value),LR=c(NA,lr),
                    boundary_p=c(NA,.5*pchisq(lr,1,lower.tail=FALSE)))
write.csv(count,"outputs/r_count.csv",row.names=FALSE)
x <- sort(read.csv("outputs/train_amounts.csv")$eur)
m <- mean(x)
# MLE shape of Gamma solves log(a)-digamma(a)=log(mean(x))-mean(log(x)).
a <- uniroot(function(a) log(a)-digamma(a)-log(m)+mean(log(x)),c(.001,1000),tol=1e-12)$root
lambda <- 1/mean(1/x-1/m)
ml <- mean(log(x))
sl <- sqrt(mean((log(x)-ml)^2))
z <- sqrt(lambda/x)
pig <- pnorm(z*(x/m-1))+exp(2*lambda/m+pnorm(-z*(x/m+1),log.p=TRUE))
distances <- function(cdf) {
 i <- seq_along(cdf)
 max(i/length(i)-cdf,cdf-(i-1)/length(i))
}
ks <- c(distances(pgamma(x,a,scale=m/a)),distances(pig),distances(plnorm(x,ml,sl)))
ll <- c(sum(dgamma(x,a,scale=m/a,log=TRUE)),
        sum(.5*log(lambda/(2*pi*x^3))-lambda*(x-m)^2/(2*m^2*x)),
        sum(dlnorm(x,ml,sl,log=TRUE)))
severity <- data.frame(family=c("Gamma","Inverse Gaussian","Log-normal"),AIC=4-2*ll,KS=ks)
write.csv(severity,"outputs/r_severity.csv",row.names=FALSE)
py <- read.csv("outputs/severity_fits.csv")
pc <- read.csv("outputs/count_fits.csv")
stopifnot(all(py$family==severity$family),max(abs(py$KS-ks))<1e-6,
          max(abs(py$AIC-severity$AIC))<.01,max(abs(pc$loglik-count$loglik))<.001)
message("R cross-check passed: count likelihoods, severity AIC and KS.")
