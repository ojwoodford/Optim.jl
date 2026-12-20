module OptimOVIExt

# The variables of OptimizationVariableInterface.jl, for the solvers that accept a variable
# that is not an array of numbers (see src/multivariate/variables.jl). Arrays of numbers
# keep Optim's own methods, which are more specific than these.

import Optim
using OptimizationVariableInterface: nvars, update, update!, copyvars, syncvars!

Optim.tangent_length(x) = Int(nvars(x))
Optim.step_variable!(to, from, step) = update!(to, from, step)
Optim.step_variable(from, step) = update(from, step)
Optim.copy_variable(x) = copyvars(x)
Optim.sync_variable!(to, from) = syncvars!(to, from)

end
