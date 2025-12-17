################################################################
## PS4_complete_fixed_final_v2.jl
################################################################

import Pkg
Pkg.add("Distributions")
using Distributions, LinearAlgebra, Printf
using Plots

##########################################################
## PARAMETERS
##########################################################
struct par_model
    beta::Float64              
    mu::Float64                
    alpha::Float64             
    delta::Float64             
    A::Float64                 
    maxits::Int64
    tol::Float64
end

par = par_model(0.95, 2.0, 0.3, 0.03, 1.0, 3000, 1e-6)

# Asset grid
Na = 300
b = -0.2
amax = 60
agrid = collect(range(b, stop=amax, length=Na))

# Productivity grid
rho = 0.9
sigma = 0.2
Ns = 5

function tauchen(mean, sd, rho, num_states; q=3)
    uncond_sd = sd/sqrt(1-rho^2)
    y = range(-q*uncond_sd, stop = q*uncond_sd, length = num_states)
    d = y[2]-y[1]
    Pi = zeros(num_states,num_states)
    for row in 1:num_states
        Pi[row,1] = cdf(Normal(),(y[1] - rho*y[row] + d/2)/sd)
        Pi[row,num_states] = 1 - cdf(Normal(), (y[num_states] - rho*y[row] - d/2)/sd)
        for col = 2:num_states-1
            Pi[row, col] = cdf(Normal(),(y[col] - rho*y[row] + d/2)/sd) - 
                           cdf(Normal(),(y[col] - rho*y[row] - d/2)/sd)
        end
    end
    yy = y .+ mean
    Pi = Pi ./ sum(Pi, dims=2)
    return Pi, yy
end

prob = tauchen(0, sigma, rho, Ns)[1]
logs = tauchen(0, sigma, rho, Ns)[2]
sgrid = exp.(logs)

##########################################################
## BLOCK 1: Value Function Iteration
##########################################################
function VFI(r, agrid, sgrid, V0, prob, par)
    Ns = length(sgrid)
    Na = length(agrid)
    w = (1-par.alpha)*(par.A*(par.alpha/(r+par.delta))^par.alpha)^(1/(1-par.alpha))

    # Precompute utility
    U = fill(-1.0e12, Ns, Na, Na)
    for is in 1:Ns
        s = sgrid[is]
        for ia in 1:Na
            a = agrid[ia]
            for ia_p in 1:Na
                a_p = agrid[ia_p]
                c = (1+r)*a + s*w - a_p
                U[is,ia,ia_p] = c > 0 ? c^(1-par.mu)/(1-par.mu) : -1.0e12
            end
        end
    end

    Vguess = copy(V0)
    Vnew = similar(Vguess)
    policy_a_index = Array{Int64}(undef, Ns, Na)
    tv = zeros(Na)

    for iter in 1:par.maxits
        for is in 1:Ns
            for ia in 1:Na
                for ia_p in 1:Na
                    EV = sum(prob[is,is_p]*Vguess[is_p,ia_p] for is_p in 1:Ns)
                    tv[ia_p] = U[is,ia,ia_p] + par.beta*EV
                end
                Vnew[is,ia], policy_a_index[is,ia] = findmax(tv)
            end
        end

        diff = maximum(abs, Vnew .- Vguess)
        if iter % 50 == 0
            @printf("VFI iter %d, supdiff = %.8e\n", iter, diff)
        end
        if diff < par.tol
            println("VFI converged in $iter iterations, supdiff = $diff")
            return policy_a_index, Vnew
        end
        Vguess .= Vnew
    end
    error("VFI did not converge after max iterations")
end

##########################################################
## BLOCK 2: Aiyagari aggregation
##########################################################
function get_stable_dist(invdist, P; tol=1e-10, max_iter=1_000_000)
    for iter in 1:max_iter
        invdist2 = invdist * P
        if maximum(abs, invdist2 .- invdist) < tol
            return invdist2
        end
        invdist .= invdist2
    end
    error("No stationary distribution found after max iterations")
end

function aiyagari(r, par, agrid, sgrid, prob, Vguess)
    Ns, Na = length(sgrid), length(agrid)
    policy_a_index, V = VFI(r, agrid, sgrid, Vguess, prob, par)

    Q = zeros(Ns,Na,Ns,Na)
    for is in 1:Ns
        for ia in 1:Na
            ia_p = policy_a_index[is,ia]
            for is_p in 1:Ns
                Q[is,ia,is_p,ia_p] += prob[is,is_p]
            end
        end
    end

    # Ensure each row sums to 1
    Qmat = reshape(Q, Ns*Na, Ns*Na)
    for i in 1:Ns*Na
        s = sum(Qmat[i,:])
        if s>0
            Qmat[i,:] ./= s
        else
            Qmat[i,:] .= 1/(Ns*Na)  # uniform fallback
        end
    end

    dist = ones(1,Ns*Na)/(Ns*Na)
    dist = get_stable_dist(dist, Qmat)
    dist ./= sum(dist)
    dist_mat = reshape(vec(dist), Ns, Na)

    agg_a = sum(dist_mat[is,ia]*agrid[ia] for is in 1:Ns, ia in 1:Na)

    return agg_a, policy_a_index, V, dist_mat
end

##########################################################
## BLOCK 3: Equilibrium interest rate
##########################################################
function excess_capital(r, par, agrid, sgrid, prob, Vguess)
    agg_a, _, _, _ = aiyagari(r, par, agrid, sgrid, prob, Vguess)
    K_demand = (par.alpha*par.A/(r+par.delta))^(1/(1-par.alpha))
    return agg_a - K_demand, agg_a, K_demand
end

function find_equilibrium_r(par, agrid, sgrid, prob; Vguess=zeros(Ns,Na), tol=1e-3, maxiter=200)
    r_scan = range(0.001, stop=0.2, length=100)
    f_scan = Float64[]
    for r in r_scan
        f, _, _ = excess_capital(r, par, agrid, sgrid, prob, Vguess)
        push!(f_scan, f)
    end
    idx = findfirst(i->f_scan[i]*f_scan[i+1]<0, 1:length(f_scan)-1)
    if idx === nothing
        error("Cannot bracket root automatically")
    end

    r_lo, r_hi = r_scan[idx], r_scan[idx+1]
    f_lo, _, _ = excess_capital(r_lo, par, agrid, sgrid, prob, Vguess)
    f_hi, _, _ = excess_capital(r_hi, par, agrid, sgrid, prob, Vguess)
    @printf("Bracket found: r_lo=%.6f, f_lo=%.6f | r_hi=%.6f, f_hi=%.6f\n", r_lo, f_lo, r_hi, f_hi)

    for iter in 1:maxiter
        r_mid = 0.5*(r_lo + r_hi)
        f_mid, agg_mid, Kd_mid = excess_capital(r_mid, par, agrid, sgrid, prob, Vguess)
        @printf("bisection iter %d: r_mid=%.6f, excess=%.6f (agg=%.4f, Kd=%.4f)\n",
                iter, r_mid, f_mid, agg_mid, Kd_mid)

        if abs(f_mid) < tol
            println("Found equilibrium r:", r_mid)
            return r_mid, agg_mid, Kd_mid
        end

        if f_lo*f_mid < 0
            r_hi, f_hi = r_mid, f_mid
        else
            r_lo, f_lo = r_mid, f_mid
        end
    end

    println("Reached max iterations, last r_mid=", r_mid, ", excess=", f_mid)
    return r_mid, agg_mid, Kd_mid
end

##########################################################
## RUN
##########################################################
Vguess = zeros(Ns,Na)

r_star, agg_star, Kd_star = find_equilibrium_r(par, agrid, sgrid, prob; Vguess=Vguess, tol=2e-3, maxiter=200)
@printf("Equilibrium interest rate r* = %.6f, aggregate assets = %.6f, K_demand = %.6f\n",
        r_star, agg_star, Kd_star)

policy_final, V_final = VFI(r_star, agrid, sgrid, Vguess, prob, par)
agg_a_final, policy_final, V_final, dist_final = aiyagari(r_star, par, agrid, sgrid, prob, Vguess)

println("Done.")

