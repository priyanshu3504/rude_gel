import torch
import torch.nn as nn
import torch.optim as optim
import torch.autograd as autograd
from torch.nn.utils import parameters_to_vector
from torch.nn.utils import vector_to_parameters

import numpy as np
import matplotlib.pyplot as plt

from scipy.integrate import solve_ivp
from scipy.interpolate import interp1d
from scipy.optimize import minimize
from scipy.fft import fft, ifft
from scipy.fft import rfft, rfftfreq


import pickle


def tbnn(sigma, gamma_d, model_weights_1, model_weights_2):
    """
    Tensor Basis Neural Network (TBNN)

    Parameters
    ----------
    sigma : iterable of length 6
        [σ11, σ22, σ33, σ12, σ13, σ23]

    gamma_d : iterable of length 6
        [γd11, γd22, γd33, γd12, γd13, γd23]

    model_weights_1
        Weights for first neural network.

    model_weights_2
        Weights for second neural network.

    Returns
    -------
    tuple
        (F11, F22, F33, F12, F13, F23)
    """

    # ---------------------------------------------------------
    # Unpack tensors
    # ---------------------------------------------------------
    sigma11, sigma22, sigma33, sigma12, sigma13, sigma23 = sigma
    gamma11, gamma22, gamma33, gamma12, gamma13, gamma23 = gamma_d

    # ---------------------------------------------------------
    # T4 = sigma @ sigma
    # ---------------------------------------------------------
    T4_11 = sigma11**2 + sigma12**2 + sigma13**2
    T4_22 = sigma12**2 + sigma22**2 + sigma23**2
    T4_33 = sigma13**2 + sigma23**2 + sigma33**2

    T4_12 = sigma11*sigma12 + sigma12*sigma22 + sigma13*sigma23
    T4_13 = sigma11*sigma13 + sigma12*sigma23 + sigma13*sigma33
    T4_23 = sigma12*sigma13 + sigma22*sigma23 + sigma23*sigma33

    # ---------------------------------------------------------
    # T5 = gamma_d @ gamma_d
    # ---------------------------------------------------------
    T5_11 = gamma11**2 + gamma12**2 + gamma13**2
    T5_22 = gamma12**2 + gamma22**2 + gamma23**2
    T5_33 = gamma13**2 + gamma23**2 + gamma33**2

    T5_12 = gamma11*gamma12 + gamma12*gamma22 + gamma13*gamma23
    T5_13 = gamma11*gamma13 + gamma12*gamma23 + gamma13*gamma33
    T5_23 = gamma12*gamma13 + gamma22*gamma23 + gamma23*gamma33

    # ---------------------------------------------------------
    # T6 = sigma@gamma + gamma@sigma
    # ---------------------------------------------------------
    T6_11 = 2*(sigma11*gamma11 + sigma12*gamma12 + sigma13*gamma13)
    T6_22 = 2*(sigma12*gamma12 + sigma22*gamma22 + sigma23*gamma23)
    T6_33 = 2*(sigma13*gamma13 + sigma23*gamma23 + sigma33*gamma33)

    T6_12 = (
        sigma11*gamma12 + sigma12*gamma22 + sigma13*gamma23 +
        gamma11*sigma12 + gamma12*sigma22 + gamma13*sigma23
    )

    T6_13 = (
        sigma11*gamma13 + sigma12*gamma23 + sigma13*gamma33 +
        gamma11*sigma13 + gamma12*sigma23 + gamma13*sigma33
    )

    T6_23 = (
        sigma12*gamma13 + sigma22*gamma23 + sigma23*gamma33 +
        gamma12*sigma13 + gamma22*sigma23 + gamma23*sigma33
    )

    # ---------------------------------------------------------
    # T7 = sigma@sigma@gamma + gamma@sigma@sigma
    # ---------------------------------------------------------
    T7_11 = 2*(T4_11*gamma11 + T4_12*gamma12 + T4_13*gamma13)
    T7_22 = 2*(T4_12*gamma12 + T4_22*gamma22 + T4_23*gamma23)
    T7_33 = 2*(T4_13*gamma13 + T4_23*gamma23 + T4_33*gamma33)

    T7_12 = (
        T4_11*gamma12 + T4_12*gamma22 + T4_13*gamma23 +
        gamma11*T4_12 + gamma12*T4_22 + gamma13*T4_23
    )

    T7_13 = (
        T4_11*gamma13 + T4_12*gamma23 + T4_13*gamma33 +
        gamma11*T4_13 + gamma12*T4_23 + gamma13*T4_33
    )

    T7_23 = (
        T4_12*gamma13 + T4_22*gamma23 + T4_23*gamma33 +
        gamma12*T4_13 + gamma22*T4_23 + gamma23*T4_33
    )

    # ---------------------------------------------------------
    # T8 = sigma@gamma@gamma + gamma@gamma@sigma
    # ---------------------------------------------------------
    T8_11 = 2*(sigma11*T5_11 + sigma12*T5_12 + sigma13*T5_13)
    T8_22 = 2*(sigma12*T5_12 + sigma22*T5_22 + sigma23*T5_23)
    T8_33 = 2*(sigma13*T5_13 + sigma23*T5_23 + sigma33*T5_33)

    T8_12 = (
        sigma11*T5_12 + sigma12*T5_22 + sigma13*T5_23 +
        T5_11*sigma12 + T5_12*sigma22 + T5_13*sigma23
    )

    T8_13 = (
        sigma11*T5_13 + sigma12*T5_23 + sigma13*T5_33 +
        T5_11*sigma13 + T5_12*sigma23 + T5_13*sigma33
    )

    T8_23 = (
        sigma12*T5_13 + sigma22*T5_23 + sigma23*T5_33 +
        T5_12*sigma13 + T5_22*sigma23 + T5_23*sigma33
    )

    # ---------------------------------------------------------
    # T9 = sigma@sigma@gamma@gamma + gamma@gamma@sigma@sigma
    # ---------------------------------------------------------
    T9_11 = 2*(T4_11*T5_11 + T4_12*T5_12 + T4_13*T5_13)
    T9_22 = 2*(T4_12*T5_12 + T4_22*T5_22 + T4_23*T5_23)
    T9_33 = 2*(T4_13*T5_13 + T4_23*T5_23 + T4_33*T5_33)

    T9_12 = (
        T4_11*T5_12 + T4_12*T5_22 + T4_13*T5_23 +
        T5_11*T4_12 + T5_12*T4_22 + T5_13*T4_23
    )

    T9_13 = (
        T4_11*T5_13 + T4_12*T5_23 + T4_13*T5_33 +
        T5_11*T4_13 + T5_12*T4_23 + T5_13*T4_33
    )

    T9_23 = (
        T4_12*T5_13 + T4_22*T5_23 + T4_23*T5_33 +
        T5_12*T4_13 + T5_22*T4_23 + T5_23*T4_33
    )

    # ---------------------------------------------------------
    # Scalar invariants
    # ---------------------------------------------------------
    lam1 = sigma11 + sigma22 + sigma33

    lam2 = T4_11 + T4_22 + T4_33

    lam3 = T5_11 + T5_22 + T5_33

    lam4 = (
        sigma11*T4_11 +
        sigma22*T4_22 +
        sigma33*T4_33 +
        2*(sigma12*T4_12 + sigma13*T4_13 + sigma23*T4_23)
    )

    lam5 = (
        gamma11*T5_11 +
        gamma22*T5_22 +
        gamma33*T5_33 +
        2*(gamma12*T5_12 + gamma13*T5_13 + gamma23*T5_23)
    )

    lam6 = (
        T4_11*T5_11 +
        T4_22*T5_22 +
        T4_33*T5_33 +
        2*(T4_12*T5_12 + T4_13*T5_13 + T4_23*T5_23)
    )

    lam7 = (T7_11 + T7_22 + T7_33) / 2

    lam8 = (T8_11 + T8_22 + T8_33) / 2

    lam9 = (T6_11 + T6_22 + T6_33) / 2

    # model_inputs = [
    #     lam1, lam2, lam3,
    #     lam4, lam5, lam6,
    #     lam7, lam8, lam9
    # ]

    # =========================================================
    # Replace these with your neural networks
    # =========================================================
    model_inputs = torch.stack([
    lam1,
    lam2,
    lam3,
    lam4,
    lam5,
    lam6,
    lam7,
    lam8,
    lam9
    ]).float()

    # Load parameter vectors into the models (equivalent to Julia's re_1/re_2)
    vector_to_parameters(model_weights_1, model_univ_1.parameters())
    vector_to_parameters(model_weights_2, model_univ_2.parameters())

    # Forward pass
    g123 = model_univ_1(model_inputs)
    g456789 = model_univ_2(model_inputs)

    g1, g2, g3 = g123
    g4, g5, g6, g7, g8, g9 = g456789

    # ---------------------------------------------------------
    # Tensor combining layer
    # ---------------------------------------------------------
    F11 = g1 + g2*sigma11 + g3*gamma11 + g4*T4_11 + g5*T5_11 + g6*T6_11 + g7*T7_11 + g8*T8_11 + g9*T9_11

    F22 = g1 + g2*sigma22 + g3*gamma22 + g4*T4_22 + g5*T5_22 + g6*T6_22 + g7*T7_22 + g8*T8_22 + g9*T9_22

    F33 = g1 + g2*sigma33 + g3*gamma33 + g4*T4_33 + g5*T5_33 + g6*T6_33 + g7*T7_33 + g8*T8_33 + g9*T9_33

    F12 = g2*sigma12 + g3*gamma12 + g4*T4_12 + g5*T5_12 + g6*T6_12 + g7*T7_12 + g8*T8_12 + g9*T9_12

    F13 = g2*sigma13 + g3*gamma13 + g4*T4_13 + g5*T5_13 + g6*T6_13 + g7*T7_13 + g8*T8_13 + g9*T9_13

    F23 = g2*sigma23 + g3*gamma23 + g4*T4_23 + g5*T5_23 + g6*T6_23 + g7*T7_23 + g8*T8_23 + g9*T9_23

    return F11, F22, F33, F12, F13, F23

def dudt_univ(t, u, p, gradv, n_weights_1, n_weights_2):
    """
    Universal differential equation (TBNN constitutive model)

    Parameters
    ----------
    t : float
        Current time.

    u : array-like, shape (6,)
        Stress tensor components:
        [σ11, σ22, σ33, σ12, σ13, σ23]

    p : array-like
        Model parameters:
            model_weights_1
            model_weights_2
            eta0
            tau

    gradv : list or tuple of callable functions
        Velocity gradient functions:
        [v11,v12,v13,v21,v22,v23,v31,v32,v33]

    n_weights_1 : int
        Number of weights in network 1.

    n_weights_2 : int
        Number of weights in network 2.

    Returns
    -------
    list
        Time derivatives of stress tensor.
    """

    # ---------------------------------------------------------
    # Unpack parameters
    # ---------------------------------------------------------
    model_weights_1 = p[:n_weights_1]
    model_weights_2 = p[n_weights_1:n_weights_1+n_weights_2]

    eta0 = p[-2]
    tau = p[-1]

    # ---------------------------------------------------------
    # Stress tensor
    # ---------------------------------------------------------
    sigma11, sigma22, sigma33, sigma12, sigma13, sigma23 = u

    # ---------------------------------------------------------
    # Velocity gradient functions
    # ---------------------------------------------------------
    v11, v12, v13, v21, v22, v23, v31, v32, v33 = gradv

    # ---------------------------------------------------------
    # Rate-of-strain tensor
    # ---------------------------------------------------------
    gamma11 = 2 * v11(t)
    gamma22 = 2 * v22(t)
    gamma33 = 2 * v33(t)

    gamma12 = v12(t) + v21(t)
    gamma13 = v13(t) + v31(t)
    gamma23 = v23(t) + v32(t)

    gamma_d = [
        gamma11,
        gamma22,
        gamma33,
        gamma12,
        gamma13,
        gamma23
    ]

    # ---------------------------------------------------------
    # Tensor Basis Neural Network
    # ---------------------------------------------------------
    F11, F22, F33, F12, F13, F23 = tbnn(
        u,
        gamma_d,
        model_weights_1,
        model_weights_2
    )

    # ---------------------------------------------------------
    # Constitutive equations
    # ---------------------------------------------------------
    dsigma11 = (
        eta0 * gamma11 / tau
        - sigma11 / tau
        + 2 * v11(t) * sigma11
        + v21(t) * sigma12
        + v31(t) * sigma13
        + sigma12 * v21(t)
        + sigma13 * v31(t)
        - F11 / tau
    )

    dsigma22 = (
        eta0 * gamma22 / tau
        - sigma22 / tau
        + 2 * v22(t) * sigma22
        + v12(t) * sigma12
        + v32(t) * sigma23
        + sigma12 * v12(t)
        + sigma23 * v32(t)
        - F22 / tau
    )

    dsigma33 = (
        eta0 * gamma33 / tau
        - sigma33 / tau
        + 2 * v33(t) * sigma33
        + v13(t) * sigma13
        + v23(t) * sigma23
        + sigma13 * v13(t)
        + sigma23 * v23(t)
        - F33 / tau
    )

    dsigma12 = (
        eta0 * gamma12 / tau
        - sigma12 / tau
        + v11(t) * sigma12
        + v21(t) * sigma22
        + v31(t) * sigma23
        + sigma11 * v12(t)
        + sigma12 * v22(t)
        + sigma13 * v32(t)
        - F12 / tau
    )

    dsigma13 = (
        eta0 * gamma13 / tau
        - sigma13 / tau
        + v11(t) * sigma13
        + v21(t) * sigma23
        + v31(t) * sigma33
        + sigma11 * v13(t)
        + sigma12 * v23(t)
        + sigma13 * v33(t)
        - F13 / tau
    )

    dsigma23 = (
        eta0 * gamma23 / tau
        - sigma23 / tau
        + v12(t) * sigma13
        + v22(t) * sigma23
        + v32(t) * sigma33
        + sigma12 * v13(t)
        + sigma22 * v23(t)
        + sigma23 * v33(t)
        - F23 / tau
    )

    return np.array([
        dsigma11,
        dsigma22,
        dsigma33,
        dsigma12,
        dsigma13,
        dsigma23
    ], dtype=np.float64)

def ensemble_solve(theta,
                   eta0s,
                   taus,
                   protocols,
                   tspans,
                   sigma0,
                   saveat,
                   n_weights_1,
                   n_weights_2):
    """
    Solve an ensemble of ODE problems.

    Parameters
    ----------
    theta : array-like
        Neural network parameters.

    eta0s : list
        List of eta0 values.

    taus : list
        List of relaxation times.

    protocols : list
        List of velocity-gradient protocols.

    tspans : list
        List of (t0, tf) tuples.

    sigma0 : array-like
        Initial stress tensor.

    saveat : ndarray
        Time points where the solution is stored.
    """

    simulations = []

    n_protocols = len(protocols)
    n_modes = len(eta0s)

    # -------------------------------------------------------
    # Loop over every protocol
    # -------------------------------------------------------
    for protocol_idx in range(n_protocols):

        gradv = protocols[protocol_idx]
        tspan = tspans[protocol_idx]

        # ---------------------------------------------------
        # Loop over every Maxwell mode
        # ---------------------------------------------------
        for mode_idx in range(n_modes):

            eta0 = eta0s[mode_idx]
            tau = taus[mode_idx]

            # Parameter vector
            p = list(theta) + [eta0, tau]

            # ODE function
            def ode(t, y):
                return dudt_univ(
                    t,
                    y,
                    p,
                    gradv,
                    n_weights_1,
                    n_weights_2,
                )

            t_eval = np.arange(
                tspan[0],
                tspan[1] + saveat,
                saveat
            )

            sol = solve_ivp(
                ode,
                tspan,
                sigma0,
                method="RK45",
                t_eval=t_eval,
                rtol=1e-6,
                atol=1e-8,
            )

            simulations.append(sol)

            return simulations

def loss_univ(theta,
              p_system,
              n_modes,
              protocols,
              tspans,
              sigma0,
              sigma12_all,
              saveat,
              n_weights_1,
              n_weights_2):
    """
    Compute the loss for the Universal Differential Equation.

    Parameters
    ----------
    theta : array-like
        Neural network parameters.

    p_system : array-like
        [eta0_1, ..., eta0_n, tau_1, ..., tau_n]

    n_modes : int
        Number of Maxwell modes.

    protocols : list
        Flow protocols.

    tspans : list
        Time spans.

    sigma0 : array-like
        Initial stress tensor.

    sigma12_all : list
        Experimental σ12 data for every protocol.

    saveat : array
        Time points.

    Returns
    -------
    float
        Normalized squared error.
    """

    loss = 0.0

    trajectories = len(protocols)

    # --------------------------------------------------------
    # Split system parameters
    # --------------------------------------------------------
    eta0s = p_system[:n_modes]
    taus = p_system[n_modes:]

    # --------------------------------------------------------
    # Solve ensemble
    # --------------------------------------------------------
    results = ensemble_solve(
        theta,
        eta0s,
        taus,
        protocols,
        tspans,
        sigma0,
        saveat,
        n_weights_1,
        n_weights_2
    )

    # --------------------------------------------------------
    # Loop over flow protocols
    # --------------------------------------------------------
    for k in range(trajectories):

        sigma12_pred = np.zeros_like(sigma12_all[k])

        # ----------------------------------------------------
        # Sum over Maxwell modes
        # ----------------------------------------------------
        for n in range(n_modes):

            sol = results[k * n_modes + n]

            # 4th component (σ12)
            sigma12 = sol.y[3, 1:]

            if sigma12.shape == sigma12_all[k].shape:
                sigma12_pred += sigma12
            else:
                loss += np.inf

        # ----------------------------------------------------
        # Relative L2 loss
        # ----------------------------------------------------
        loss += (
            np.sum((sigma12_all[k] - sigma12_pred) ** 2)
            / np.sum(sigma12_all[k] ** 2)
        )

    return loss

def solve_ude_mm(protocol,
                 tspan,
                 theta,
                 p,
                 n_modes,
                 saveat,
                 sigma0,
                 n_weights_1,
                 n_weights_2):
    """
    Solve the multimode Universal Differential Equation (TBNN).

    Parameters
    ----------
    protocol : tuple/list
        Velocity-gradient functions.

    tspan : tuple
        (t0, tf)

    theta : array-like
        Neural network parameters.

    p : array-like
        [eta0_1, ..., eta0_n, tau_1, ..., tau_n]

    n_modes : int

    saveat : float
        Time interval for saving.

    sigma0 : array-like
        Initial stress tensor.

    Returns
    -------
    t : ndarray
        Time points.

    sigma_data : ndarray
        Stress tensor components (6 × N).
    """

    # ---------------------------------------------------------
    # Split parameters
    # ---------------------------------------------------------
    eta0s = p[:n_modes]
    taus = p[n_modes:]

    # ---------------------------------------------------------
    # Time vector
    # ---------------------------------------------------------
    t = np.arange(
        tspan[0],
        tspan[1] + saveat,
        saveat
    )

    sigma_data = np.zeros((6, len(t)))

    # ---------------------------------------------------------
    # Solve each Maxwell mode
    # ---------------------------------------------------------
    for n in range(n_modes):

        params = list(theta) + [eta0s[n], taus[n]]

        def ode(time, y):
            return dudt_univ(
                time,
                y,
                params,
                protocol,
                n_weights_1,
                n_weights_2
            )

        sol = solve_ivp(
            ode,
            tspan,
            sigma0,
            method="Radau",      # closest SciPy solver to Rodas4()
            t_eval=t
        )

        sigma_data += sol.y

    return t, sigma_data

# ---------------------------------------------------------
# Define the simple shear deformation protocol
# ---------------------------------------------------------

def v11(t):
    return 0.0

def v12(t):
    return 0.0

def v13(t):
    return 0.0

def v22(t):
    return 0.0

def v23(t):
    return 0.0

def v31(t):
    return 0.0

def v32(t):
    return 0.0

def v33(t):
    return 0.0


# ---------------------------------------------------------
# Initial stress tensor
# ---------------------------------------------------------

sigma0 = np.zeros(6, dtype=np.float32)

# Equivalent to:
# sigma0 = np.array([0, 0, 0, 0, 0, 0], dtype=np.float32)


# ---------------------------------------------------------
# Multimode Giesekus model parameters
# ---------------------------------------------------------

Gm = np.float32(37585.0)
taum = np.float32(0.557)

# ---------------------------------------------------------
# Storage arrays
# ---------------------------------------------------------

sigma12_all = []
gamma12_all = []
N1_all = []
t_all = []

# ---------------------------------------------------------
# Frequencies
# ---------------------------------------------------------

freqs = [1]

num_freqs = len(freqs)

# Number of amplitudes for each frequency
num_amps = [4]

# ---------------------------------------------------------
# Protocol container
# ---------------------------------------------------------

protocols = [None] * sum(num_amps)

# ---------------------------------------------------------
# Read experimental data
# ---------------------------------------------------------

for l in range(num_freqs):

    w = freqs[l]

    for k in range(num_amps[l]):

        # -------------------------------------------------
        # Read CSV file
        # -------------------------------------------------
        filename = f"data/gel_{w}rads_{k+1}.csv"

        data = np.loadtxt(
            filename,
            delimiter=",",
            dtype=np.float32
        )

        # -------------------------------------------------
        # Store experimental data
        # -------------------------------------------------
        t_all.append(data[4::5, 3] / taum)

        sigma12_data = data[4::5, 5]
        N1_data = data[4::5, 2]

        sigma12_all.append(sigma12_data / Gm)

        gamma12_all.append(data[4::5, 4])

        N1_all.append((N1_data - N1_data[0]) / Gm)

        # -------------------------------------------------
        # Compute strain-rate using finite difference
        # -------------------------------------------------
        gamma_dot_fd = (
            np.diff(data[:, 4])
            /
            np.diff(data[:, 3] / taum)
        )

        # Midpoint time
        t_mid = (
            data[1:, 3] +
            data[:-1, 3]
        ) / (2 * taum)

        # -------------------------------------------------
        # Linear interpolation
        # -------------------------------------------------
        interp = interp1d(
            t_mid,
            gamma_dot_fd,
            kind="linear",
            fill_value="extrapolate"
        )

        def gamma_dot_fun(t, interpolator=interp):
            return interpolator(t)

        # -------------------------------------------------
        # Velocity-gradient tensor
        # -------------------------------------------------
        gradv = [
            v11,
            v12,
            v13,
            gamma_dot_fun,
            v22,
            v23,
            v31,
            v32,
            v33,
        ]

        protocols[sum(num_amps[:l]) + k] = gradv



# ---------------------------------------------------------
# Time span
# ---------------------------------------------------------

tspan = (0.0, t_all[-1][-1])

saveat = t_all[-1][-1] / len(t_all[-1])

# Equivalent to:
# tspans = [tspan, tspan, ..., tspan]
tspans = [tspan] * 11


# ---------------------------------------------------------
# Neural Network 1
# Equivalent to:
#
# Flux.Chain(
#     Dense(9,32,tanh,bias=false),
#     Dense(32,32,tanh,bias=false),
#     Dense(32,3,bias=false)
# )
# ---------------------------------------------------------

model_univ_1 = nn.Sequential(
    nn.Linear(9, 32, bias=False),
    nn.Tanh(),
    nn.Linear(32, 32, bias=False),
    nn.Tanh(),
    nn.Linear(32, 3, bias=False)
)


# ---------------------------------------------------------
# Neural Network 2
# Equivalent to:
#
# Flux.Chain(
#     Dense(9,32,tanh),
#     Dense(32,32,tanh),
#     Dense(32,6)
# )
# ---------------------------------------------------------

model_univ_2 = nn.Sequential(
    nn.Linear(9, 32),
    nn.Tanh(),
    nn.Linear(32, 32),
    nn.Tanh(),
    nn.Linear(32, 6)
)


# ---------------------------------------------------------
# Equivalent of Flux.destructure
# ---------------------------------------------------------

p_model_1 = parameters_to_vector(
    model_univ_1.parameters()
).detach().clone()

p_model_2 = parameters_to_vector(
    model_univ_2.parameters()
).detach().clone()


# Number of weights in each network
n_weights_1 = p_model_1.numel()
n_weights_2 = p_model_2.numel()


# ---------------------------------------------------------
# Start continuation training from this protocol
# ---------------------------------------------------------

# choose start_at > len(protocols) to skip training
start_at = 1

# ---------------------------------------------------------
# Load model weights if continuing training
# ---------------------------------------------------------

if start_at > 1:
    # Load the previously saved parameter vector
    p_model = torch.load("weights_603.pth")

    n_weights_1 = len(p_model_1)
    n_weights_2 = len(p_model_2)

else:
    # Start from scratch with all-zero parameter vector
    n_weights_1 = len(p_model_1)
    n_weights_2 = len(p_model_2)

    p_model = torch.zeros(
        n_weights_1 + n_weights_2,
        dtype=torch.float32
    )


# ---------------------------------------------------------
# Parameters of the linear response (η0, τ)
# ---------------------------------------------------------

eta0 = np.array([1.0], dtype=np.float32)
tau = np.array([1.0], dtype=np.float32)

# Number of Maxwell modes
n_modes = len(eta0)

# Equivalent to Julia:
# p_system = Float32[η0; τ]
p_system = np.concatenate((eta0, tau)).astype(np.float32)

# ---------------------------------------------------------
# Initial parameter vector
# ---------------------------------------------------------

# Equivalent to:
# θ0 = zeros(Float32, size(p_model))
theta0 = torch.zeros_like(p_model)

# Equivalent to:
# θi = p_model
theta_i = p_model.clone()

# ---------------------------------------------------------
# Training bookkeeping
# ---------------------------------------------------------

iteration = 0
losses = []

# ---------------------------------------------------------
# Callback function
# ---------------------------------------------------------

def callback(theta, loss, protocols, tspans, sigma0, sigma12_all):
    global iteration, losses

    iteration += 1

    # Store the loss value
    if isinstance(loss, torch.Tensor):
        losses.append(loss.item())
    else:
        losses.append(loss)

    # Uncomment these lines to save the model at each iteration
    # filename = f"weights/weights_{iteration}.pth"
    # torch.save(theta, filename)

    print(loss)
    print(iteration)

    # Julia returns false to continue optimization
    return False

# ---------------------------------------------------------
# Continuation training loop
# ---------------------------------------------------------

optimizer = torch.optim.Adam(
    list(model_univ_1.parameters()) +
    list(model_univ_2.parameters()),
    lr=1e-3,
    amsgrad=True
)

for k in range(start_at, len(protocols) + 1):

    # Optimize for 200 iterations
    for epoch in range(200):

        optimizer.zero_grad()

        loss = loss_univ(
            theta_i,
            p_system,
            n_modes,
            protocols[:k],
            tspans[:k],
            sigma0,
            sigma12_all,
            saveat,
            n_weights_1,
            n_weights_2
        )

        # Backpropagation
        loss.backward()

        optimizer.step()

        # Update parameter vector
        theta_i = torch.nn.utils.parameters_to_vector(
            list(model_univ_1.parameters()) +
            list(model_univ_2.parameters())
        ).detach().clone()

        # Callback
        callback(
            theta_i,
            loss,
            protocols[:k],
            tspans[:k],
            sigma0,
            sigma12_all
        )

    # Save model after each continuation stage
    torch.save(
        {
            "model1": model_univ_1.state_dict(),
            "model2": model_univ_2.state_dict(),
            "theta": theta_i,
        },
        "tbnn.pth"
    )

# ---------------------------------------------------------
# Plot the training curve
# ---------------------------------------------------------

plt.figure(figsize=(6, 4))
plt.semilogy(losses)
plt.xlabel("Iteration")
plt.ylabel("Loss")
plt.title("Training Curve")
plt.grid(True)
plt.show()

# ---------------------------------------------------------
# Test the UDE on a new condition
# ---------------------------------------------------------

target = ["σ12", "σ12", "σ12", "σ12"]

Gp_data = []
Gpp_data = []
gamma0_data = []
N1_zero_data = []
N1_range_data = []
N1_phase_data = []

# ---------------------------------------------------------
# Evaluate trained TBNN
# ---------------------------------------------------------

for k in range(len(protocols)):

    # -----------------------------------------------------
    # Get data
    # -----------------------------------------------------
    t_data = taum * t_all[k]

    sigma12_data = Gm * sigma12_all[k]

    gamma12_data = gamma12_all[k]

    N1_data = Gm * N1_all[k]

    # -----------------------------------------------------
    # Fourier Transform
    # -----------------------------------------------------
    sigma12_fft = rfft(sigma12_data)

    gamma12_fft = rfft(gamma12_data)

    N1_fft = rfft(N1_data)

    omega_fft = (
        2
        * np.pi
        * rfftfreq(
            len(sigma12_data),
            (len(t_data) - 1) / (t_data[-1] - t_data[0]),
        )
    )

    # -----------------------------------------------------
    # First and second harmonics
    # -----------------------------------------------------
    I_min = np.argmin(np.abs(omega_fft - 1))

    I_min_2 = np.argmin(np.abs(omega_fft - 2))

    G1 = sigma12_fft[I_min] / gamma12_fft[I_min]

    N1_2 = N1_fft[I_min_2] / gamma12_fft[I_min]

    # -----------------------------------------------------
    # Store quantities
    # -----------------------------------------------------
    Gp_data.append(np.real(G1))

    Gpp_data.append(np.imag(G1))

    gamma0_data.append(
        np.abs(gamma12_fft[I_min]) / len(gamma12_fft)
    )

    N1_zero_data.append(np.mean(N1_data))

    N1_range_data.append(
        np.max(N1_data[-600:]) - np.min(N1_data[-600:])
    )

    N1_phase_data.append(np.angle(N1_2))

    # -----------------------------------------------------
    # Solve UDE before training
    # -----------------------------------------------------
    t_pre, sol_pre = solve_ude_mm(
        protocols[k],
        tspan,
        theta0,
        p_system,
        n_modes,
        saveat,
        sigma0,
        n_weights_1,
        n_weights_2,
    )

    t_pre = taum * t_pre

    sol_pre = Gm * sol_pre

    sigma12_pre = sol_pre[3, :]

    N1_pre = sol_pre[0, :] - sol_pre[1, :]

    N2_pre = sol_pre[1, :] - sol_pre[2, :]

    # -----------------------------------------------------
    # Solve UDE after training
    # -----------------------------------------------------
    t_post, sol_post = solve_ude_mm(
        protocols[k],
        tspan,
        theta_i,
        p_system,
        n_modes,
        saveat,
        sigma0,
        n_weights_1,
        n_weights_2,
    )

    t_post = taum * t_post

    sol_post = Gm * sol_post

    sigma12_post = sol_post[3, :]

    N1_post = sol_post[0, :] - sol_post[1, :]

    N2_post = sol_post[1, :] - sol_post[2, :]

    # -----------------------------------------------------
    # Plot
    # -----------------------------------------------------
    plt.figure(figsize=(6, 4))

    if target[k] == "σ12":

        plt.plot(
            gamma12_data,
            sigma12_pre[1:],
            "b--",
            linewidth=2,
            label="Pre-training",
        )

        plt.plot(
            gamma12_data,
            sigma12_post[1:],
            "r-",
            linewidth=2,
            label="Post-training",
        )

        plt.plot(
            gamma12_data[::20],
            sigma12_data[::20],
            "ko",
            label="Data",
        )

    elif target[k] == "N1":

        plt.plot(
            gamma12_data,
            N1_pre[1:],
            "b--",
            linewidth=2,
        )

        plt.plot(
            gamma12_data,
            N1_post[1:],
            "r-",
            linewidth=2,
        )

        # Sliding-window smoothing
        N1_smooth = N1_data.copy()

        for i in range(10, len(N1_data) - 10):

            N1_smooth[i] = np.mean(
                N1_data[i - 10 : i + 11]
            )

        plt.plot(
            gamma12_data[::5],
            N1_smooth[::5],
            "ko",
        )

    elif target[k] == "N2":

        plt.plot(
            t_pre,
            N2_pre,
            "b--",
            linewidth=2,
        )

        plt.plot(
            t_post,
            N2_post,
            "r-",
            linewidth=2,
        )

    elif target[k] == "ηE":

        plt.plot(
            t_pre,
            -N2_pre - N1_pre,
            "b--",
            linewidth=2,
        )

        plt.plot(
            t_post,
            -N2_post - N1_post,
            "r-",
            linewidth=2,
        )

    # -----------------------------------------------------
    # Figure formatting
    # -----------------------------------------------------
    plt.tick_params(
        axis="both",
        direction="in",
        which="both",
        right=True,
        top=True,
        labelsize=12,
    )

    plt.tight_layout()

    plt.savefig(f"test{k + 1}.pdf")

    plt.close()
    
# ---------------------------------------------------------
# Storage arrays
# ---------------------------------------------------------

Gp_pre = []
Gpp_pre = []
N1_pre = []
N1_phase_pre = []
N1_range_pre = []

Gp_post = []
Gpp_post = []
N1_post = []
N1_phase_post = []
N1_range_post = []

gamma0 = []

# ---------------------------------------------------------
# Oscillation frequency
# ---------------------------------------------------------

omega = 1.0

# Equivalent to:
# 10 .^ (range(-2, log10(3), length=50))
gamma0_values = np.logspace(-2, np.log10(3), 50)

for gamma0_i in gamma0_values:

    gamma0.append(gamma0_i)

    # -----------------------------------------------------
    # Strain-rate protocol
    # -----------------------------------------------------

    def gamma_dot_fun(t, g=gamma0_i):
        return g * taum * omega * np.cos(taum * omega * t)

    gradv = [
        v11,
        v12,
        v13,
        gamma_dot_fun,
        v22,
        v23,
        v31,
        v32,
        v33,
    ]

    # -----------------------------------------------------
    # Solve UDE
    # -----------------------------------------------------

    t_pre, sol_pre = solve_ude_mm(
        gradv,
        tspan,
        theta0,
        p_system,
        n_modes,
        saveat,
        sigma0,
        n_weights_1,
        n_weights_2,
    )

    t_post, sol_post = solve_ude_mm(
        gradv,
        tspan,
        theta_i,
        p_system,
        n_modes,
        saveat,
        sigma0,
        n_weights_1,
        n_weights_2,
    )

    # -----------------------------------------------------
    # Convert to dimensional quantities
    # -----------------------------------------------------

    t_pre = taum * t_pre

    gamma12 = gamma0_i * np.sin(omega * t_pre)

    sol_pre *= Gm
    sol_post *= Gm

    sigma12_pre = sol_pre[3, :]
    sigma12_post = sol_post[3, :]

    # -----------------------------------------------------
    # FFT
    # -----------------------------------------------------

    sigma12_pre_fft = rfft(sigma12_pre)

    sigma12_post_fft = rfft(sigma12_post)

    gamma12_fft = rfft(gamma12)

    omega_fft = (
        2
        * np.pi
        * rfftfreq(
            len(sigma12_pre),
            (len(t_pre) - 1) / (t_pre[-1] - t_pre[0]),
        )
    )

    I_min = np.argmin(np.abs(omega_fft - 1))

    # -----------------------------------------------------
    # Normal stress
    # -----------------------------------------------------

    N1_pre_signal = sol_pre[0, :] - sol_pre[1, :]

    N1_post_signal = sol_post[0, :] - sol_post[1, :]

    N1_pre_fft = rfft(N1_pre_signal)

    N1_post_fft = rfft(N1_post_signal)

    I_min_2 = np.argmin(np.abs(omega_fft - 2))

    N1_2_pre = (
        N1_pre_fft[I_min_2]
        / gamma12_fft[I_min]
    )

    N1_2_post = (
        N1_post_fft[I_min_2]
        / gamma12_fft[I_min]
    )

    # -----------------------------------------------------
    # Dynamic moduli
    # -----------------------------------------------------

    G1_pre = (
        sigma12_pre_fft[I_min]
        / gamma12_fft[I_min]
    )

    G1_post = (
        sigma12_post_fft[I_min]
        / gamma12_fft[I_min]
    )

    Gp_pre.append(np.real(G1_pre))
    Gpp_pre.append(np.imag(G1_pre))

    N1_pre.append(np.mean(N1_pre_signal))

    N1_range_pre.append(
        np.max(N1_pre_signal)
        - np.min(N1_pre_signal)
    )

    Gp_post.append(np.real(G1_post))
    Gpp_post.append(np.imag(G1_post))

    N1_post.append(np.mean(N1_post_signal))

    N1_range_post.append(
        np.max(N1_post_signal)
        - np.min(N1_post_signal)
    )

    N1_phase_pre.append(np.angle(N1_2_pre))

    N1_phase_post.append(np.angle(N1_2_post))


# ---------------------------------------------------------
# Convert lists to NumPy arrays (needed for vector operations)
# ---------------------------------------------------------

gamma0 = np.array(gamma0)

Gp_pre = np.array(Gp_pre)
Gpp_pre = np.array(Gpp_pre)

Gp_post = np.array(Gp_post)
Gpp_post = np.array(Gpp_post)

N1_pre = np.array(N1_pre)
N1_post = np.array(N1_post)

gamma0_data = np.array(gamma0_data)
Gp_data = np.array(Gp_data)
Gpp_data = np.array(Gpp_data)
N1_zero_data = np.array(N1_zero_data)

# ---------------------------------------------------------
# Create figure
# ---------------------------------------------------------

fig, ax = plt.subplots(2, 1, figsize=(6, 8))

# =========================================================
# Top plot
# =========================================================

ax[0].loglog(gamma0[:10], Gp_pre[:10], "r--")
ax[0].loglog(gamma0[:10], Gpp_pre[:10], "b--")

ax[0].loglog(gamma0, Gp_post, "r-")
ax[0].loglog(gamma0, Gpp_post, "b-")

ax[0].loglog(
    gamma0_data[:3],
    Gp_data[:3],
    "ro",
    fillstyle="none"
)

ax[0].loglog(
    gamma0_data[:3],
    Gpp_data[:3],
    "bo",
    fillstyle="none"
)

ax[0].loglog(
    gamma0_data[3:],
    Gp_data[3:],
    "ro"
)

ax[0].loglog(
    gamma0_data[3:],
    Gpp_data[3:],
    "bo"
)

ax[0].tick_params(
    axis="both",
    direction="in",
    which="both",
    right=True,
    top=True,
    labelsize=12
)

# Hide x-axis tick labels on the top plot
ax[0].set_xticklabels([])

# =========================================================
# Bottom plot
# =========================================================

ax[1].loglog(
    gamma0[:10],
    N1_pre[:10] / gamma0[:10]**2,
    "--",
    color="purple"
)

ax[1].loglog(
    gamma0,
    N1_post / gamma0**2,
    "-",
    color="purple"
)

ax[1].loglog(
    gamma0_data,
    N1_zero_data / gamma0_data**2,
    linestyle="",
    marker="o",
    color="purple"
)

ax[1].tick_params(
    axis="both",
    direction="in",
    which="both",
    right=True,
    top=True,
    labelsize=12
)

# ---------------------------------------------------------
# Adjust subplot spacing
# ---------------------------------------------------------

plt.subplots_adjust(
    wspace=0,
    hspace=0
)

plt.tight_layout()

plt.show()
