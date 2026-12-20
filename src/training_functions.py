"""Dimerization networks: stoichiometry matrices, equilibrium input-output responses, and the sleep-wake
training loops used in the paper."""
import numpy as np
import eqtk
import itertools
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from tqdm import tqdm

def create_network(num_mon):
    num_dim = int((num_mon + 1)*(num_mon/2))
    N = np.zeros([num_dim, (num_mon + num_dim)])
    start_row_idx = 0
    end_row_idx = 0
    for k in range(0,num_mon):
        num_eqns = num_mon - k # number of rows in my block
        start_row_idx = end_row_idx
        end_row_idx = start_row_idx + num_eqns
        for i in range(start_row_idx, end_row_idx): 
            N[i,k] = -1 # monomers that are reacting
            N[i,(i-start_row_idx)%(num_mon)+k] -= 1 # monomers that are reacting
            N[i,i+num_mon] = 1 # dimers being formed
    return N

def make_conc_mat(num_mon, x):
    """
    - takes a concentration vector and forms a 1 + num_mon x num_mon array where each element after the first column a_ij = Dij (thus, sum over row i = total conc of species i)
    - the first column contains the concentrations of unbound monomers
    - returns concentration matrix
    """
    num_dim = int((num_mon + 1) * (num_mon/2))
    conc_matrix = np.zeros([num_mon, num_mon])
    dim_conc = x[num_mon:] # make list containing only dimer concentrations
    start_idx = 0
    stop_idx = num_mon
    
    # iterate through all species
    for i in range(0, num_mon):
        conc_matrix[i, i:num_mon] = dim_conc[start_idx:stop_idx]
        start_idx = stop_idx
        stop_idx = start_idx + num_mon - i - 1
        conc_matrix[:,i] = conc_matrix[i,:]
        
        conc_matrix[i,i] = 2 * conc_matrix[i,i]
    unbound_conc = np.array(x[0:num_mon])
    final_conc_matrix = np.insert(conc_matrix, 0, unbound_conc.T, axis=1)
    return final_conc_matrix

def find_input(num_mon, x, input_idx=0):
    """
    - takes a network and finds what the input is (i.e. total concentration of input species)
    - returns input concentration
    """
    conc_matrix = make_conc_mat(num_mon, x)
    return np.sum(conc_matrix[input_idx,:])

def change_input(num_mon, x, target_input, input_idx=0):
    """
    - takes a network and changes its input (i.e. total concentration of input monomer) to a target input
    - returns the new network (but with all species in their unbound monomer form)
    """
    x_new = np.zeros_like(x)
    conc_matrix = make_conc_mat(num_mon, x)
    for i in range(0, num_mon):
        x_new[i] = np.sum(conc_matrix[i,:])
    x_new[input_idx] = target_input
    return x_new

def find_output(num_mon, x, K, N, test_input, input_idx=0, output_idx=1):
    """
    - takes a network and determines the output for a test input
    - returns output
    """
    x = change_input(num_mon, x, test_input, input_idx=input_idx)
    x = eqtk.solve(x, K=K, N=N)
    return x[output_idx]

def make_xNK(n, x_log_min=-3, x_log_max=3, G_log_min=-7, G_log_max=5):
    d = int((n+1) * (n/2))
    x = np.zeros([n+d])
    x[:n] = 10 ** np.random.uniform(x_log_min, x_log_max, n)
    N = create_network(n)
    G = np.random.uniform(-7, 5, d)
    K = np.exp(G)
    return x, N, K

def find_dimer_idx(n, monomer_1_idx, monomer_2_idx):
    if (monomer_1_idx > monomer_2_idx):
        k = monomer_2_idx
        j = monomer_1_idx
    elif (monomer_1_idx >= n) or (monomer_2_idx >= n):
        raise Exception('Invalid monomer index. Must be less than or equal to n.')
    else:
        k = monomer_1_idx
        j = monomer_2_idx
    return int((k + 1) * n - ((k - 1) * k)/2 + (j - k))

def find_x_idx(n, output_idx):
    '''
    finds indices for elements of x to delete in clamped phase
    these are the indices corresonding to Mi and Dii
    '''
    k = output_idx
    indices = []
    indices.append(k)
    indices.append(int((k + 1) * n - ((k - 1) * k) / 2))
    if k >= n:
        raise Exception('Invalid output index. Output index must be less than the number of monomers.')
    return indices

def find_K_idx(n, output_idx): # assumes output is a monomer
    '''
    returns list of indices in K matrix to be modified in clamped phase

    inputs
    -------
    n : int, number of monomers
    output_idx : int, x index of output monomer

    outputs
    -------
    indices : list, indices of K values that need to be modified and deleted
    '''
    j = output_idx
    idx_to_change = []
    idx_to_del = []
    if output_idx == 0:
        return [x for x in range(j+1, n)], [0]
    for k in range(1, output_idx+1): # number of rounds = output index
        idx_to_change.append(j)
        j = j + (n - k)
        if k == output_idx: # i.e. at last round
            idx_to_del.append(j)
            idx_to_change = idx_to_change + [x for x in range(j+1, j + (n - output_idx))]
        if output_idx >= n:
            raise Exception('Invalid output index. Output index must be less than the number of monomers.')
    return idx_to_change, idx_to_del

def set_simple_log_ticks(ax,which,log_lowerbound,log_upperbound,max_labels=4):
    '''
    Set ticks for a simple log axis.

    Parameters
    ----------
    ax : matplotlib axis
    which: str
        'x', 'y', or 'both'
    log_lowerbound : int
        Lower bound of log axis, in log10 scale
    log_upperbound : int
        Upper bound of log axis, in log10 scale
    max_labels : int
        Maximum number of labels to use, for even number of ticks. Default is 4.
    '''
    if (log_upperbound-log_lowerbound)%2==0:
        xtick_label_ids = np.linspace(0,log_upperbound-log_lowerbound,max_labels-1)
    else:
        xtick_label_ids = np.linspace(0,log_upperbound-log_lowerbound,max_labels)
    minor_ticks = list(itertools.chain.from_iterable([[(10**x)*y for y in np.arange(2,10)] for \
                        x in range(log_lowerbound,log_upperbound)]))+[10**log_upperbound]
    if which=='x' or which=='both':
        ax.set_xticks(np.logspace(log_lowerbound,log_upperbound,log_upperbound-log_lowerbound+1),labels=[f'$10^{{{log:.0f}}}$' if i in xtick_label_ids \
                                                            else '' for i,log in enumerate(np.linspace(log_lowerbound,log_upperbound,log_upperbound-log_lowerbound+1))],\
                                                                fontname='Helvetica Neue')
        ax.xaxis.set_minor_locator(mticker.FixedLocator(minor_ticks))
    if which=='y' or which=='both':
        ax.set_yticks(np.logspace(log_lowerbound,log_upperbound,log_upperbound-log_lowerbound+1),labels=[f'$10^{{{log:.0f}}}$' if i in xtick_label_ids \
                                                            else '' for i,log in enumerate(np.linspace(log_lowerbound,log_upperbound,log_upperbound-log_lowerbound+1))],\
                                                                fontname='Helvetica Neue')
        ax.yaxis.set_minor_locator(mticker.FixedLocator(minor_ticks))

def gather(num_mon, x):
    """
    - returns the network (but with all species in their unbound monomer form)
    """
    x_new = np.zeros_like(x)
    conc_matrix = make_conc_mat(num_mon, x)
    for i in range(0, num_mon):
        x_new[i] = np.sum(conc_matrix[i,:])
    return x_new
    
def create_trimer_network(num_mon):
    """
    Creates a stoichiometry matrix for a network where monomers can form trimers.
    Each trimer is formed from three monomers, and all possible combinations are allowed.
    
    Parameters:
    -----------
    num_mon : int
        Number of monomer species in the network
        
    Returns:
    --------
    N : numpy.ndarray
        Stoichiometry matrix where:
        - First num_mon columns represent monomers
        - Remaining columns represent trimers
        - Each row represents a trimerization reaction
    """
    # Calculate number of possible trimers (combinations of 3 monomers)
    num_trim = int(num_mon * (num_mon - 1) * (num_mon - 2) / 6)
    
    # Initialize stoichiometry matrix
    # Rows: number of trimerization reactions
    # Columns: monomers + trimers
    N = np.zeros([num_trim, (num_mon + num_trim)])
    
    # Keep track of current row
    current_row = 0
    
    # Iterate through all possible combinations of 3 monomers
    for i in range(num_mon):
        for j in range(i + 1, num_mon):
            for k in range(j + 1, num_mon):
                # Set coefficients for reactants (monomers)
                N[current_row, i] = -1  # First monomer
                N[current_row, j] = -1  # Second monomer
                N[current_row, k] = -1  # Third monomer
                
                # Set coefficient for product (trimer)
                N[current_row, num_mon + current_row] = 1
                
                current_row += 1
                
    return N

def reformat_idx(idx_list):
    new_idx_list = []
    for i, index in enumerate(idx_list):
        new_idx_list.append(index-i)
    return new_idx_list

# functions for iris classification accuracy plots

def find_output_v2(num_mon, x, K, N, test_input, input_idx=[0], output_idx=1):  # any number of inputs, one output
    """
    - takes a network and determines the output for a test input
    - returns output
    """
    for i, input_i in enumerate(input_idx):
        x = change_input(num_mon, x, test_input[i], input_idx=input_i)
    x = eqtk.solve(x, K=K, N=N)
    return x[output_idx]

def make_iris_classification_accuracy_plots(n, x_initial, x_trained, K, N, input_idx, output_idx, iris_data, threshold=0.1):
    """
    Create 2x6 grid showing iris data points colored by species and marked by correctness
    - Row 1: Initial classifications (before training)
    - Row 2: Trained classifications (after training)
    - Setosa: Orange triangles (correct) or Red triangles (incorrect)
    - Versicolor: Blue squares (correct) or Red squares (incorrect)
    """
    d = int((n + 1) * (n / 2))
    feature_names = ['Sepal Length', 'Sepal Width', 'Petal Length', 'Petal Width']
    
    # Get all iris data
    iris_features = iris_data.iloc[:, :4].values  # All 4 features
    iris_species = iris_data['true species'].values  # True labels
    iris_source = iris_data['test_or_train'].values  # 'test' or 'train'
    
    # Get network predictions for all iris data points (both initial and trained)
    initial_predictions = []
    trained_predictions = []
    
    for i in range(len(iris_features)):
        # Create input vector for this iris sample
        input_vec = np.zeros(n + d)
        for j, feature_idx in enumerate(input_idx):
            input_vec[feature_idx] = iris_features[i, j]
        
        # Get initial network prediction
        initial_pred = find_output_v2(n, x_initial, K, N, input_vec, input_idx=input_idx, output_idx=output_idx)
        initial_predictions.append(initial_pred)
        
        # Get trained network prediction
        trained_pred = find_output_v2(n, x_trained, K, N, input_vec, input_idx=input_idx, output_idx=output_idx)
        trained_predictions.append(trained_pred)
    
    initial_predictions = np.array(initial_predictions)
    trained_predictions = np.array(trained_predictions)
    
    # Determine correct/incorrect classifications for both
    initial_classifications = (initial_predictions > threshold).astype(int).flatten()
    trained_classifications = (trained_predictions > threshold).astype(int).flatten()

    # Create masks for species and correctness
    setosa_mask = iris_species == 0
    versicolor_mask = iris_species == 1
    
    initial_correct_mask = (initial_classifications == np.abs(iris_species - [1] * 100))
    initial_incorrect_mask = ~initial_correct_mask
    trained_correct_mask = (trained_classifications == np.abs(iris_species - [1] * 100))
    trained_incorrect_mask = ~trained_correct_mask

    # Create masks for test and train
    test_mask = iris_source == 'test'
    train_mask = iris_source == 'train'
    
    # Create 2x6 subplot grid
    fig, axes = plt.subplots(2, 6, figsize=(32, 10))
    
    plot_idx = 0
    for i in range(4):
        for j in range(i+1, 4):
            col = plot_idx
            
            # Top row: Initial classifications
            ax_initial = axes[0, col]
            
            # Setosa - correct (orange triangles)
            setosa_initial_correct = setosa_mask & initial_correct_mask
            ax_initial.scatter(iris_features[setosa_initial_correct, i], iris_features[setosa_initial_correct, j], 
                              c='orange', s=180, marker='^', alpha=0.7, label='Setosa Correct')
            
            # Setosa - incorrect (red triangles)
            setosa_initial_incorrect = setosa_mask & initial_incorrect_mask
            ax_initial.scatter(iris_features[setosa_initial_incorrect, i], iris_features[setosa_initial_incorrect, j], 
                              c='red', s=180, marker='^', alpha=0.7, label='Setosa Incorrect')
            
            # Versicolor - correct (blue squares)
            versicolor_initial_correct = versicolor_mask & initial_correct_mask
            ax_initial.scatter(iris_features[versicolor_initial_correct, i], iris_features[versicolor_initial_correct, j], 
                              c='#0C7BDC', s=100, marker='s', alpha=0.7, linewidth=2.5, label='Versicolor Correct')
            
            # Versicolor - incorrect (red squares)
            versicolor_initial_incorrect = versicolor_mask & initial_incorrect_mask
            ax_initial.scatter(iris_features[versicolor_initial_incorrect, i], iris_features[versicolor_initial_incorrect, j], 
                              c='red', s=100, marker='s', alpha=0.7, linewidth=2.5, label='Versicolor Incorrect')

            # Setosa and versicolor - plot test points
            ax_initial.scatter(iris_features[test_mask, i], iris_features[test_mask, j], 
                              facecolor='none', edgecolor='black', s=320, marker='o', linewidth=2.5, alpha=0.8, label='Test')
            
            ax_initial.set_xscale('log')
            ax_initial.set_yscale('log')
            ax_initial.set_ylabel(feature_names[j], fontsize=25)

            # Make bounding box and tick marks thicker
            ax_initial.tick_params(width=2.5, length=7, labelsize=20)
            ax_initial.tick_params(width=2, length=4, which='minor')  # Minor ticks

            for spine in ax_initial.spines.values():
                spine.set_linewidth(2.5)
            
            # Bottom row: Trained classifications
            ax_trained = axes[1, col]
            
            # Setosa - correct (orange triangles)
            setosa_trained_correct = setosa_mask & trained_correct_mask
            ax_trained.scatter(iris_features[setosa_trained_correct, i], iris_features[setosa_trained_correct, j], 
                              c='orange', s=180, marker='^', alpha=0.7, label='Setosa Correct')
            
            # Setosa - incorrect (red triangles)
            setosa_trained_incorrect = setosa_mask & trained_incorrect_mask
            ax_trained.scatter(iris_features[setosa_trained_incorrect, i], iris_features[setosa_trained_incorrect, j], 
                              c='red', s=180, marker='^', alpha=0.7, label='Setosa Incorrect')
            
            # Versicolor - correct (blue squares)
            versicolor_trained_correct = versicolor_mask & trained_correct_mask
            ax_trained.scatter(iris_features[versicolor_trained_correct, i], iris_features[versicolor_trained_correct, j], 
                              c='#0C7BDC', s=100, marker='s', alpha=0.7, linewidth=2.5, label='Versicolor Correct')
            
            # Versicolor - incorrect (red squares)
            versicolor_trained_incorrect = versicolor_mask & trained_incorrect_mask
            ax_trained.scatter(iris_features[versicolor_trained_incorrect, i], iris_features[versicolor_trained_incorrect, j], 
                              c='red', s=100, marker='s', alpha=0.7, linewidth=2.5, label='Versicolor Incorrect')

            # Setosa and versicolor - plot test points
            ax_trained.scatter(iris_features[test_mask, i], iris_features[test_mask, j], 
                              facecolor='none', edgecolor='black', s=320, marker='o', alpha=0.8, linewidth=2.5, label='Test')
            
            ax_trained.set_xscale('log')
            ax_trained.set_yscale('log')
            ax_trained.set_xlabel(feature_names[i], fontsize=25)
            ax_trained.set_ylabel(feature_names[j], fontsize=25)

            # Make bounding box and tick marks thicker
            ax_trained.tick_params(width=2.5, length=7, labelsize=20)
            ax_trained.tick_params(width=2, length=4, which='minor')  # Minor ticks

            for spine in ax_trained.spines.values():
                spine.set_linewidth(2.5)
            
            plot_idx += 1
    
    plt.tight_layout()
    return fig


def train_network(num_mon, x_free, N, K, training_data, input_idx=[0], output_idx=[1], extra_intxn_idx=[], max_it=2000, tol=1e-13, eta=1e-1, show_progress=True, return_outputs=False, solve_tol=None):
    """
    Train a dimerization network using the Boltzmann-machine learning rule.

    Each epoch alternates between a free phase (network runs at equilibrium under
    the input stimulus) and a clamped phase (the output monomer is additionally
    held at its target concentration). Monomer concentrations are nudged toward
    the clamped equilibrium and away from the free equilibrium.

    Parameters
    ----------
    num_mon : int
        Number of monomer species.
    x_free : array-like
        Initial concentration vector (monomers + dimers).
    N : ndarray
        Stoichiometry matrix.
    K : array-like
        Equilibrium constants.
    training_data : list of [input_conc, target_output]
        Each element is [list_of_input_concentrations, scalar_target_output].
    input_idx : list of int
        Indices of input monomer(s).
    output_idx : list of int
        Index of output monomer (single element).
    extra_intxn_idx : list of int
        Indices of monomers whose concentrations are held fixed during training
        (e.g. those involved in unintended interactions).
    max_it : int
        Number of training epochs.
    tol : float
        Unused.
    eta : float
        Learning rate.
    show_progress : bool
        Whether to display a tqdm progress bar.
    return_outputs : bool
        If True, also return outputs_hist (see below). Does not change the training itself.
    solve_tol : float or None
        Tolerance passed to eqtk.solve (None: eqtk's default, 1e-7). With very large inputs (Fig. 3d, input totals
        up to ~1e7) the default leaves large mass-balance errors in species with small totals; Fig. 3d uses 1e-13.

    Returns
    -------
    x_free : ndarray
        Trained concentration vector.
    training_error_arr : ndarray, shape (2, max_it)
        Row 0: epoch indices (1-indexed). Row 1: MSE at each epoch.
    x_hist : ndarray, shape (max_it, num_mon)
        Monomer concentrations at the end of each epoch.
    delta_x_hist : ndarray, shape (max_it, 3)
        Norms of free, clamped, and total weight updates per epoch.
    outputs_hist : ndarray, shape (max_it, len(training_data))
        Only if return_outputs=True. Free-phase (sleep) output monomer concentration for each
        training point, computed at the start of each epoch (i.e. row i is the output after i updates).
        The paper's loss, RMS over training points of ln(output/target), is computed from this.
    """
    solve_kw = {} if solve_tol is None else {"tol": solve_tol}
    x_hist = np.zeros([max_it, num_mon])
    outputs_hist = np.zeros([max_it, len(training_data)])
    training_error = []
    delta_x_hist = np.zeros([max_it, 3])

    iterator = tqdm(range(max_it), desc='Training epoch', disable=not show_progress)

    for i in iterator:
        current_training_error = 0
        delta_x = np.zeros([num_mon])
        delta_x_free = np.zeros([num_mon])
        delta_x_clamped = np.zeros([num_mon])

        for k_data, data in enumerate(training_data):
            input_conc = data[0]
            target_output = data[1]

            # Update input concentration
            for j, input_i in enumerate(input_idx):
                x_free = change_input(num_mon, x_free, input_conc[j], input_idx=input_i)

            # Run free phase
            x_free = eqtk.solve(x_free, N=N, K=K, **solve_kw)
            outputs_hist[i, k_data] = np.ravel(x_free[output_idx[:]])[0]

            # Calculate training error
            current_training_error += (x_free[output_idx[:]] - target_output)**2

            # Set up clamped phase
            x_free_mod = x_free.copy()
            Mi_idx, Dii_idx = find_x_idx(num_mon, output_idx[0])
            x_free_mod = np.delete(x_free, [Mi_idx, Dii_idx])

            N_clamped = N.copy()
            N_clamped = np.delete(N_clamped, (Dii_idx - num_mon), axis=0)  # remove row for output dimer Dii
            N_clamped = np.delete(N_clamped, [Mi_idx, Dii_idx], axis=1)    # remove columns for Mi and Dii

            # Redefine equilibrium constants involving the output monomer Mi
            K_clamped = K.copy()
            k_change, k_del = find_K_idx(num_mon, output_idx[0])
            K_clamped[k_change] = K[k_change] * target_output
            K_clamped = np.delete(K_clamped, (k_del))

            # Run clamped phase
            x_clamped = eqtk.solve(x_free_mod, N_clamped, K_clamped, **solve_kw)
            x_clamped = np.insert(x_clamped, output_idx, target_output)                       # reinsert Mi
            x_clamped = np.insert(x_clamped, (num_mon + k_del[0]), (K[k_del] * target_output ** 2))  # reinsert Dii

            # Accumulate weight updates
            delta_x_free += eta * (-np.log(x_free[:num_mon]))
            delta_x_clamped += eta * np.log(x_clamped[:num_mon])

        # Record training error for this epoch
        training_error.append(current_training_error[0])

        # Store per-epoch weight update norms
        delta_x = (delta_x_free + delta_x_clamped)
        delta_x_hist[i, :] = (
            np.linalg.norm(delta_x_free / len(training_data)),
            np.linalg.norm(delta_x_clamped / len(training_data)),
            np.linalg.norm(delta_x / len(training_data)),
        )

        # Update free concentrations (input and extra_intxn monomers are held fixed)
        x_free = gather(num_mon, x_free)
        idx_to_change = np.delete(np.arange(0, num_mon, 1), input_idx + extra_intxn_idx + output_idx)
        a = np.greater(x_free[idx_to_change] + (delta_x[idx_to_change] / len(training_data)),
                       np.zeros(len(x_free[idx_to_change])))
        if np.all(a):
            x_free[idx_to_change] += delta_x[idx_to_change] / len(training_data)
        else:
            idx_to_keep = np.where(a == False)
            idx_to_change_to_edit = idx_to_change.tolist()
            for idx in idx_to_keep[0].tolist():
                idx_to_change_to_edit.remove(idx_to_change[idx])
            idx_to_change_to_edit = np.array(idx_to_change_to_edit)
            x_free[idx_to_change_to_edit.astype(int)] += delta_x[idx_to_change_to_edit.astype(int)] / len(training_data)

        # Store monomer concentrations for this epoch
        x_hist[i, :] = x_free[:num_mon]

    training_error_arr = np.zeros([2, max_it])
    training_error_arr[0, :] = np.arange(1, max_it + 1, 1)
    training_error_arr[1, :] = np.array(training_error[:])

    if return_outputs:
        return x_free, training_error_arr, x_hist, delta_x_hist, outputs_hist
    return x_free, training_error_arr, x_hist, delta_x_hist


def train_network_pavlovian(x_hidden_init, N_sleep, K_sleep, N_wake, K_wake,
                             vF_total_sleep, vF_target,
                             n_hidden=1, max_it=50000, tol=1e-3, eta=0.02,
                             show_progress=True, return_outputs=False):
    """
    Train a Pavlovian dimerization network under receptor model v2 boundary conditions.

    The bell species (V_B) is a bath with fixed free concentration, pre-absorbed
    into K_sleep and K_wake. Only hidden species are updated.

    Sleep (free) phase:   V_F total = vF_total_sleep conserved;
                          V_B free absorbed into K_sleep.
    Wake (clamped) phase: V_F free = vF_target clamped;
                          V_B free absorbed into K_wake.

    Update rule (same as train_network):
        H_i_total += eta * log(H_i_free_wake / H_i_free_sleep)

    Convergence is declared when max_i |log(H_i_free_wake / H_i_free_sleep)| < tol.

    Parameters
    ----------
    x_hidden_init : float or array-like, shape (n_hidden,)
        Initial total concentrations of hidden species.
    N_sleep : ndarray, shape (n_rxn_sleep, n_col_sleep)
        Stoichiometry matrix for sleep phase (V_B absorbed).
        Species order in c0: [V_F, H_1, ..., H_n, effective dimers...].
    K_sleep : array-like, shape (n_rxn_sleep,)
        Equilibrium constants for sleep phase reactions.
    N_wake : ndarray, shape (n_rxn_wake, n_col_wake)
        Stoichiometry matrix for wake phase (V_B and V_F absorbed).
        Species order in c0: [H_1, ..., H_n, effective dimers...].
    K_wake : array-like, shape (n_rxn_wake,)
        Equilibrium constants for wake phase reactions.
    vF_total_sleep : float
        Total concentration of food species conserved in sleep.
    vF_target : float
        Target free concentration of food species (clamped in wake).
    n_hidden : int
        Number of hidden species.
    max_it : int
        Maximum number of training epochs.
    tol : float
        Convergence threshold on max_i |gap_i|.
    eta : float
        Learning rate.
    show_progress : bool
        Whether to display a tqdm progress bar.
    return_outputs : bool
        If True, also return vf_hist (see below). Does not change the training itself.

    Returns
    -------
    x_hidden_trained : ndarray, shape (n_hidden,)
        Trained hidden species total concentrations.
    training_error_arr : ndarray, shape (2, n_epochs)
        Row 0: epoch indices (1-indexed). Row 1: MSE at each epoch.
    x_hist : ndarray, shape (n_epochs, n_hidden)
        Hidden species total concentrations used in each epoch, i.e. *before* that epoch's
        update (row i = value after i updates). The value after the last update is x_hidden_trained.
    vf_hist : ndarray, shape (n_epochs,)
        Only if return_outputs=True. Sleep-phase free [V_F] in each epoch (same epochs as x_hist).
    """
    x_hidden = np.atleast_1d(np.array(x_hidden_init, dtype=float)).copy()
    if len(x_hidden) != n_hidden:
        raise ValueError(f"x_hidden_init length {len(x_hidden)} must equal n_hidden={n_hidden}")

    n_col_sleep = N_sleep.shape[1]
    n_col_wake  = N_wake.shape[1]

    x_hist_list = []
    train_err   = []
    vf_hist     = []

    iterator = tqdm(range(max_it + 1), desc='Training epoch', disable=not show_progress)

    for i in iterator:
        # Sleep (free) phase: [V_F_total, H_1_tot, ..., H_n_tot, 0, ...]
        c0_s = np.zeros(n_col_sleep)
        c0_s[0] = vF_total_sleep
        c0_s[1:1 + n_hidden] = x_hidden
        c_s      = eqtk.solve(c0_s, N=N_sleep, K=K_sleep)
        vf_s     = float(c_s[0])
        h_free_s = c_s[1:1 + n_hidden].astype(float)

        # Wake (clamped) phase: [H_1_tot, ..., H_n_tot, 0, ...]
        c0_w = np.zeros(n_col_wake)
        c0_w[0:n_hidden] = x_hidden
        c_w      = eqtk.solve(c0_w, N=N_wake, K=K_wake)
        h_free_w = c_w[0:n_hidden].astype(float)

        # Training error and history
        train_err.append((vf_s - vF_target) ** 2)
        vf_hist.append(vf_s)
        x_hist_list.append(x_hidden.copy())

        # Gap for each hidden species
        gap = np.where((h_free_w > 0) & (h_free_s > 0),
                       np.log(h_free_w / h_free_s), 0.0)

        if np.max(np.abs(gap)) < tol:
            break

        x_hidden = np.maximum(x_hidden + eta * gap, 1e-30)

    n_epochs = len(train_err)
    x_hist = np.array(x_hist_list)   # shape (n_epochs, n_hidden)

    training_error_arr = np.zeros([2, n_epochs])
    training_error_arr[0, :] = np.arange(1, n_epochs + 1)
    training_error_arr[1, :] = train_err

    if return_outputs:
        return x_hidden.copy(), training_error_arr, x_hist, np.array(vf_hist)
    return x_hidden.copy(), training_error_arr, x_hist