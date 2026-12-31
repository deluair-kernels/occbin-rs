# Base R independent implementation. Matrices are imported outside the timer.
args <- commandArgs(TRUE)
root <- args[1]
read_model <- function(key) {
  f <- dget(file.path(root, paste0(key, ".R")))
  f$shocks <- matrix(readBin(file.path(root, paste0(key, ".bin")), "double",
                             f$k*f$T, endian="little"), f$k)
  f
}

backward <- function(f, g, e, need_q=FALSE) {
  last <- max(c(0L, which(g != 0L)))
  if (last >= length(g)) stop("horizon exceeded")
  p <- f$p
  q <- f$q
  d <- numeric(f$n)
  ps <- ds <- vector("list",last)
  for (i in rev(seq_len(last))) {
    a <- f$regs[[g[i]+1L]]
    rhs <- cbind(-a$c, -a$d - a$a %*% d)
    if (i==1L) rhs <- cbind(rhs, if (need_q) -a$e else -a$e %*% e)
    sol <- solve(a$b + a$a %*% p, rhs)
    ps[[i]] <- p <- sol[,seq_len(f$n)]
    ds[[i]] <- d <- sol[,f$n+1L]
  }
  if (last && need_q) q <- sol[,f$n+1L+seq_len(f$k)]
  impact <- if (last && !need_q) sol[,f$n+2L] else q %*% e
  list(p=p,d=d,q=q,ps=ps,ds=ds,impact=impact,last=last)
}

forward <- function(f, g, b, prev, impact) {
  y <- matrix(0,f$n,f$H)
  x <- prev
  for (i in seq_len(f$H)) {
    x <- if (i <= b$last) b$ps[[i]] %*% x + b$ds[[i]] else f$p %*% x
    if (i==1L) x <- x + impact
    y[,i] <- x
  }
  ng <- g
  for (con in f$cons) {
    on <- bitwAnd(g,con$bit)!=0L
    bind <- drop(con$b %*% y) + con$bo > 1e-12
    relax <- drop(con$r %*% y) + con$ro > 1e-12
    ng <- ng + con$bit * ((!on & bind) - (on & relax))
  }
  list(x=y[,1],g=ng)
}

simulate <- function(f) {
  out <- matrix(0,f$n,f$T)
  masks <- integer(f$T)
  for (t in seq_len(f$T)) {
    if ((t-1) %% f$length == 0) {
      x <- numeric(f$n)
      g <- integer(f$H)
    } else g <- c(g[-1],0L)
    e <- f$shocks[,t]
    for (iter in 1:100) {
      b <- backward(f,g,e)
      z <- forward(f,g,b,x,b$impact)
      if (all(g==z$g)) break
      if (iter==100) stop("regime iteration limit")
      g <- z$g
    }
    out[,t] <- x <- z$x
    masks[t] <- g[1]
  }
  list(states=out,mask=masks)
}

timed <- function(fn) {
  warm <- Sys.time()
  while (as.numeric(Sys.time()-warm,units="secs")<0.05) out <- fn()
  out <- fn()
  elapsed <- numeric(7)
  for (i in seq_len(7)) {
    start <- Sys.time()
    out <- fn()
    elapsed[i] <- 1000*as.numeric(Sys.time()-start,units="secs")
  }
  cat(sprintf("%.9g",elapsed),"\n")
  out
}

for (key in c("nk","credit","wage","stress")) {
  f <- read_model(key)
  out <- timed(function() simulate(f))
  con <- file(file.path(root,paste0(key,".rout")),"wb")
  writeBin(as.double(out$states),con,endian="little")
  writeBin(as.raw(out$mask),con)
  close(con)
}

# Joint shock/regime inversion and PKF with one-step-back verification.
likelihood <- function(f, ys, pkf) {
  H <- diag(6)[1:3,]
  S <- diag(c(1e-4,2.5e-5,2.5e-5))
  R <- diag(c(1e-6,1e-6,1e-7))
  x <- numeric(6)
  g <- integer(f$H)
  ll <- 0
  if (pkf) {
    P <- f$p
    V <- f$q %*% S %*% t(f$q)
    repeat {
      inc <- P %*% V %*% t(P)
      V <- V + inc
      if (max(abs(inc))<1e-15) break
      P <- P %*% P
    }
    steps <- vector("list",ncol(ys))
  } else {
    precision <- solve(S)
    constant <- -0.5*(3*log(2*pi)+as.numeric(determinant(S)$modulus))
  }
  for (i in seq_len(ncol(ys))) {
    g <- c(g[-1],0L)
    for (iter in 1:40) {
      b <- backward(f,g,numeric(3),TRUE)
      p <- b$p
      q <- b$q
      a <- p %*% x + b$d
      v <- ys[,i] - H %*% a
      if (pkf) {
        B <- p %*% V %*% t(p) + q %*% S %*% t(q)
        F <- H %*% B %*% t(H) + R
        W <- solve(F)
        gain <- B %*% t(H) %*% W
        L <- diag(6) - gain %*% H
        w <- t(H) %*% W %*% v
        e <- S %*% t(q) %*% w
        prev <- x + V %*% t(p) %*% w
        value <- -0.5*(3*log(2*pi)+as.numeric(determinant(F)$modulus)+drop(t(v)%*%W%*%v))
      } else {
        J <- H %*% q
        if (rcond(J)<1e-14) {
          g[] <- 0L
          next
        }
        e <- solve(J,v)
        prev <- x
        value <- constant - 0.5*drop(t(e)%*%precision%*%e) - as.numeric(determinant(J)$modulus)
      }
      z <- forward(f,g,b,prev,q %*% e)
      if (all(g==z$g)) break
      g <- z$g
    }
    if (iter==40) stop("filter iteration limit")
    ll <- ll + value
    if (pkf) {
      steps[[i]] <- list(p=p,q=q,B=B,a=a,L=L,W=W,w=w)
      x <- a + gain %*% v
      V <- L %*% B %*% t(L) + gain %*% R %*% t(gain)
      V <- (V+t(V))/2
    } else x <- z$x
  }
  if (!pkf) return(ll)
  lambda <- numeric(6)
  info <- matrix(0,6,6)
  states <- matrix(0,6,ncol(ys))
  shocks <- matrix(0,3,ncol(ys))
  covs <- vector("list",ncol(ys))
  for (i in rev(seq_along(steps))) {
    s <- steps[[i]]
    r <- s$w + t(s$L) %*% lambda
    N <- t(H) %*% s$W %*% H + t(s$L) %*% info %*% s$L
    states[,i] <- s$a + s$B %*% r
    shocks[,i] <- S %*% t(s$q) %*% r
    covs[[i]] <- s$B - s$B %*% N %*% s$B
    lambda <- t(s$p) %*% r
    info <- t(s$p) %*% N %*% s$p
  }
  c(ll,states,shocks)
}

f <- read_model("nk")
ys <- matrix(readBin(file.path(root,"ys.bin"),"double",3*f$T,endian="little"),3)
for (key in c("inversion","pkf_pks")) {
  out <- timed(function() likelihood(f,ys,key=="pkf_pks"))
  writeBin(out,file.path(root,paste0(key,".rout")),endian="little")
}
