# Nonogram solver

Belief propagation (turbo decoding) over row/column clue automata, with
seeded restarts, reinforcement, and a long second phase for large puzzles
under a global deterministic work budget. An exact DFS repair with bitset
line propagation fixes the cells BP is confident about and searches the rest.
