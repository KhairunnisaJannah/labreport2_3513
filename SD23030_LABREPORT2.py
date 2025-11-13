"""
Streamlit App: Genetic Algorithm - Bit Pattern Search

This application demonstrates a Genetic Algorithm (GA) that evolves bitstrings
to maximize a fitness function. The function achieves its maximum value when
the number of ones equals 50, and the maximum fitness value is 80.

Default parameters:
- Population size: 300
- Chromosome length: 80
- Generations: 50
- Target ones: 50
"""

import streamlit as st
import numpy as np
import pandas as pd
import random

# -----------------------------------------------------------
# GENETIC ALGORITHM FUNCTIONS
# -----------------------------------------------------------

def initialize_population(pop_size, chrom_length):
    """Initialize population with random 0s and 1s."""
    return np.random.randint(0, 2, size=(pop_size, chrom_length), dtype=np.int8)

def fitness_function(population, target_ones=50, max_fitness=80):
    """Calculate fitness based on how close the number of ones is to target."""
    ones_count = population.sum(axis=1)
    fitness = max_fitness - np.abs(ones_count - target_ones)
    return fitness

def selection(population, fitness):
    """Tournament selection: pick best of 3 random individuals."""
    new_pop = []
    for _ in range(len(population)):
        contenders_idx = np.random.choice(len(population), size=3, replace=False)
        best_idx = contenders_idx[np.argmax(fitness[contenders_idx])]
        new_pop.append(population[best_idx])
    return np.array(new_pop)

def crossover(parent1, parent2, crossover_rate):
    """Single-point crossover between two parents."""
    if random.random() > crossover_rate:
        return parent1.copy(), parent2.copy()
    point = random.randint(1, len(parent1) - 1)
    child1 = np.concatenate([parent1[:point], parent2[point:]])
    child2 = np.concatenate([parent2[:point], parent1[point:]])
    return child1, child2

def mutate(chromosome, mutation_rate):
    """Flip bits randomly with given mutation probability."""
    for i in range(len(chromosome)):
        if random.random() < mutation_rate:
            chromosome[i] = 1 - chromosome[i]
    return chromosome

def create_next_generation(population, crossover_rate, mutation_rate):
    """Generate the next population using crossover and mutation."""
    next_pop = []
    np.random.shuffle(population)
    for i in range(0, len(population), 2):
        parent1 = population[i]
        if i + 1 < len(population):
            parent2 = population[i + 1]
        else:
            parent2 = population[np.random.randint(len(population))]

        child1, child2 = crossover(parent1, parent2, crossover_rate)
        next_pop.append(mutate(child1, mutation_rate))
        next_pop.append(mutate(child2, mutation_rate))
    return np.array(next_pop[:len(population)])


# -----------------------------------------------------------
# STREAMLIT APP
# -----------------------------------------------------------

st.set_page_config(page_title="Genetic Algorithm - Bit Pattern", layout="wide")
st.title("Genetic Algorithm: Bit Pattern Search")
st.markdown(
    """
This application simulates a Genetic Algorithm (GA) to evolve bit patterns.
The fitness function reaches its maximum (80) when the number of ones equals 50.
"""
)

# Sidebar Parameters
with st.sidebar:
    st.header("GA Parameters")
    pop_size = st.number_input("Population size", 10, 2000, 300, 10)
    chrom_length = st.number_input("Chromosome length", 10, 500, 80, 1)
    generations = st.number_input("Generations", 1, 500, 50, 1)
    target_ones = st.number_input("Target number of ones", 0, chrom_length, 50, 1)
    crossover_rate = st.slider("Crossover rate", 0.0, 1.0, 0.8)
    mutation_rate = st.slider("Mutation rate", 0.0, 0.3, 0.01)
    random_seed = st.number_input("Random seed (0 = random)", 0, 99999, 0)

# Set seed for reproducibility
if random_seed != 0:
    np.random.seed(random_seed)
    random.seed(random_seed)

# Run button
if st.button("Run Genetic Algorithm"):
    # Initialize population
    population = initialize_population(pop_size, chrom_length)

    best_fitness_list = []
    avg_fitness_list = []
    best_ones_list = []

    for gen in range(generations):
        fitness = fitness_function(population, target_ones)
        best_idx = np.argmax(fitness)
        best_fitness = fitness[best_idx]
        avg_fitness = np.mean(fitness)
        ones_count = population[best_idx].sum()

        best_fitness_list.append(best_fitness)
        avg_fitness_list.append(avg_fitness)
        best_ones_list.append(ones_count)

        # Selection and reproduction
        selected = selection(population, fitness)
        population = create_next_generation(selected, crossover_rate, mutation_rate)

    # Final results
    fitness = fitness_function(population, target_ones)
    best_idx = np.argmax(fitness)
    best_chrom = population[best_idx]
    best_fitness = fitness[best_idx]
    best_ones = best_chrom.sum()

    st.subheader("Final Result")
    st.metric("Best Fitness", f"{best_fitness:.2f}")
    st.metric("Best Ones Count", f"{best_ones} / {chrom_length}")
    st.code("".join(best_chrom.astype(str)))

    # Charts
    st.subheader("GA Progress Over Generations")
    df = pd.DataFrame({
        "Generation": range(1, generations + 1),
        "Best Fitness": best_fitness_list,
        "Average Fitness": avg_fitness_list,
        "Best Ones Count": best_ones_list
    })
    st.line_chart(df.set_index("Generation")[["Best Fitness", "Average Fitness"]])
    st.line_chart(df.set_index("Generation")[["Best Ones Count"]])

    # Distribution of final population
    ones_counts = population.sum(axis=1)
    st.subheader("Distribution of Ones in Final Population")
    st.bar_chart(pd.Series(ones_counts).value_counts().sort_index())

    # Export CSV
    result_df = pd.DataFrame({
        "bitstring": ["".join(ind.astype(str)) for ind in population],
        "ones_count": ones_counts,
        "fitness": fitness
    })
    csv = result_df.to_csv(index=False)
    st.download_button(
        label="Download Final Population CSV",
        data=csv,
        file_name="final_population.csv",
        mime="text/csv"
    )

# Footer
st.markdown("---")
st.caption("Developed for Laboratory Report on Search Algorithms (Genetic Algorithm).")
