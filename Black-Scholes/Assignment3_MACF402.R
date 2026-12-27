

#############################################################################
############################## ASSIGNMENT 3  ################################
#############################################################################

#############################################################################
################################ NUMBER 1  ##################################
#############################################################################

###############################a)####################################

S=100
Strike=100
r=0.02
TT=0.5
mu=0.1
sigma=0.25
isput=FALSE

BSOptionPrice = function( S,Strike,r,TT,sigma,isput ){
  #Has been validated  
  d1= (log(S/Strike) + (r+0.5*sigma^2)*TT)/(sigma*sqrt(TT))
  d2= d1 - sigma*sqrt(TT)
  
  if(isput==TRUE){
    OptionPrice = Strike*exp(-r*TT)*pnorm(-d2) - S*pnorm(-d1) 
  }else{
    OptionPrice = S*pnorm(d1) - Strike*exp(-r*TT)*pnorm(d2)
  }
  
  return(OptionPrice)
  
}

BSCallPrice = BSOptionPrice ( S,Strike,r,TT,sigma,isput )


###############################b)####################################

npaths=10000
theseed=22
isPmeasure=TRUE

sizestepdaily = 1/252
sizestepweekly = 1/52
sizestepmonthly = 1/12

nstepsdaily = TT/ sizestepdaily
nstepsweekly = TT/ sizestepweekly
nstepsmonthly = TT/ sizestepmonthly


SimulateStockPaths = function(  Szero, mu, r, sigma, nsteps, sizestep,  npaths, theseed, isPmeasure ){
  #Simulates the Geometric Brownian Motion
  #     
  #
  #     RESULTS WERE VERIFIED!!!
  #
  #     INPUT
  #       Szero : a initial price of the path
  #       mu = annualized drift
  #       r = annualized risk-free rate  
  #       sigma = annualized volatility
  #                   i.e. return follows N[sizestep*(mu_i - 0.5*sigma^2), sizestep*sigma^2_i]
  #       nsteps = number of observed values per path (excluding the initial value) 
  #       sizestep = length of each time step (time bewtween consecutive observations)
  #       npaths = number of simulated paths
  #       theseed = random seed for random number generation
  #       isPmeasure = Boolean variable indicating if the simulation is done under P (TRUE) or under Q (FALSE)
  #     
  #     OUTPUT
  #       StockPaths = a npaths*(nsteps+1) matrix containing paths of the Geometric Brownian Motion     
  
  if(isPmeasure==TRUE){
    drift = mu
  }else{
    drift = r
  }
  
  returnmean = (drift-0.5*sigma*sigma)*sizestep
  returnstd = sigma*sqrt(sizestep)
  
  set.seed(theseed)
  rgaus = matrix(rnorm(npaths*nsteps, mean = 0, sd = 1), nrow=npaths,ncol=nsteps)
  
  ######### GET YIELDS ################## 
  #yieldpaths = matrix(0,nrow = npaths, ncol = nsteps)
  
  yieldpaths = returnmean + returnstd*rgaus;
  
  
  cumyieldspre = matrix(0,nrow = npaths, ncol = nsteps)   
  for (j in 1:npaths){
    cumyieldspre[j,] =  cumsum(yieldpaths[j,]) #cumulative yields
  }
  cumyields = cbind(matrix(0 ,nrow=npaths,ncol=1),cumyieldspre)
  
  StockPaths = Szero*exp(cumyields)
  
  x = StockPaths
  return(x)
  
}


Dailypaths=SimulateStockPaths(  Szero=S, mu, r, sigma, nstepsdaily, sizestepdaily,  npaths, theseed, isPmeasure )
Weeklypaths=SimulateStockPaths(  Szero=S, mu, r, sigma, nstepsweekly, sizestepweekly,  npaths, theseed, isPmeasure )
Monthlypaths=SimulateStockPaths(  Szero=S, mu, r, sigma, nstepsmonthly, sizestepmonthly,  npaths, theseed, isPmeasure )

###############################c)####################################

InitCapital = BSCallPrice

BSDeltaHedgeErrors = function(  Stockpaths, Strike, r, sigma, sizestep, isput, InitCapital ){
  #Applies Black-Scholes delta hedge to stock paths
  #     
  #
  #     INPUT
  #       Szero : a initial price of the path
  #       Strike : option strike
  #       r = annualized risk-free rate  
  #       sigma = annualized volatility
  #       sizestep = length of each time step (time bewtween consecutive observations)
  #       isput : FALSE if Call, TRUE if put.
  #     
  #     OUTPUT
  #       StockPaths = a npaths*(nsteps+1) matrix containing paths of the Geometric Brownian Motion     
  

  #get number of observations of underlying
  npaths = dim(Stockpaths)[1]
  totalobs= dim(Stockpaths)[2]
  
  
  #returns the option's terminal value
  if (isput==FALSE){
    C=pmax(Stockpaths[,totalobs]-Strike,0)
  }else{ 
    C=pmax(Strike-Stockpaths[,totalobs],0)
  }
  
  TT = sizestep*(totalobs-1)
  
  #computes deltas (phi, nb of stocks in portfolio at each period)
  maturityvec=sizestep*seq(from=(totalobs-1), to= 1, by=-1)
  maturitymat = matrix(rep(maturityvec,npaths), nrow = npaths, ncol = totalobs-1, byrow=TRUE)
  
  Y=Stockpaths[,1:(totalobs-1)]
  
  d1 = (log(Y/Strike) + (r + .5 * sigma*sigma)*maturitymat) / ( sigma * sqrt(maturitymat) )
  Phimat=pnorm(d1) 
  
  if (isput==TRUE){
    Phimat=Phimat-1
  }
  
  #Gross risk free and dividends rate
  GrossyieldRF = exp(r*sizestep)
  
  #compute the amount of $ in bank account at each period
  Portvalmat=matrix(0,nrow =npaths, ncol = totalobs) #value of replicating portfolio
  CASHmat=matrix(0,nrow =npaths, ncol = totalobs-1) #amount of money (NOT NUMBER OF SHARES) invested in risk-free asset in portfolio
  
  Portvalmat[,1] = InitCapital
  #CASHmat[,1]=InitCapital-Phimat[,1]*PathStock[,1]
  
  
  for (timeit in 1:(totalobs-1)){
  
    CASHmat[,timeit] = Portvalmat[,timeit]-Phimat[,timeit]* Stockpaths[,timeit];
    Portvalmat[,timeit+1] = Phimat[,timeit]*Stockpaths[,timeit+1]+CASHmat[,timeit]*GrossyieldRF ;
  
  }
  
  
  #Hedging error
  V=Portvalmat[,totalobs]
  err = C-V

  return(err)

}


DailyBSHedgeError=BSDeltaHedgeErrors(  Dailypaths, Strike, r, sigma, sizestepdaily, isput, InitCapital )
WeeklyBSHedgeError=BSDeltaHedgeErrors(  Weeklypaths, Strike, r, sigma, sizestepweekly, isput, InitCapital )
MonthlyBSHedgeError=BSDeltaHedgeErrors(  Monthlypaths, Strike, r, sigma, sizestepmonthly, isput, InitCapital )

###############################d)####################################

dUnhedged <- density(pmax(0, Monthlypaths[,nstepsmonthly+1]- Strike) - InitCapital*exp(r*TT))
dDaily <- density(DailyBSHedgeError) # returns the density data
dWeekly <- density(WeeklyBSHedgeError) # returns the density data
dMonthly <- density(MonthlyBSHedgeError) # returns the density data

plot(dDaily, main ='Delta Hedging Error density', 
     xlab = "Error", 
     ylab = "Density",
     xlim=c(-5, 10),
     #ylim=c(ymin, ymax) 
     )
lines(dWeekly,col='blue')
lines(dMonthly,col='red')
lines(dUnhedged,col='green')
legend(x=5, y=0.8, legend=c("Daily", "Weekly", "Monthly","Unhedged"), col=c("black","blue","red","green"), lty=c(1,1) )



