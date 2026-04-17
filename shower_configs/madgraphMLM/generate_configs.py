import numpy as np

# Parameter values
param_values = {
    "__SSALPHAS__": [0.098, 0.118, 0.138],
    "__TSALPHAS__": [0.098, 0.118, 0.138],
    "__SPALPHAS__": [0.098, 0.118, 0.138],
    "__CORERADIUS__": [0.42, 0.62, 0.72],
    "__COREFRACTION__": [0.3, 0.5, 0.8],
    "__ECMPOW__": [0.01, 0.022, 0.033]
}

# Number of LHS samples
n_samples = 9

def lhs_sampling(param_values, n_samples):
    """ Generate Latin Hypercube Samples for the given parameter values."""
    n_params = len(param_values)
    result = np.zeros((n_samples, n_params))
    
    for i, (key, values) in enumerate(param_values.items()):
        repeats = (n_samples // len(values)) + 1
        shuffled = np.random.permutation(values * repeats)[:n_samples]
        result[:, i] = shuffled
    return result

# Generate samples: fix the seed so that we always the same set
np.random.seed(42)
theta_samples = lhs_sampling(
    param_values, 
    n_samples
)

# Generate configuration files for each sample 
param_names = list(param_values.keys())
for i, row in enumerate(theta_samples):
    point = {
        name: val for name, val in zip(param_names, row)
    }

    with open("template_mlm.cmnd", "r") as template_file:
        template = template_file.read()

    for key, value in point.items():
        template = template.replace(key, str(value))
    
    with open(f"config_{i}.cmdn", "w") as config_file:
        config_file.write(template)

