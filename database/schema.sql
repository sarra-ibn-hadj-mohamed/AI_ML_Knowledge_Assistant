
-- Activation des clés étrangères
PRAGMA foreign_keys = ON;

-- Table 1 : Catégories
CREATE TABLE IF NOT EXISTS categories (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    description TEXT NOT NULL
);

-- Table 2 : Algorithmes
CREATE TABLE IF NOT EXISTS algorithms (
    id INTEGER PRIMARY KEY,
    category_id INTEGER NOT NULL,
    name TEXT NOT NULL UNIQUE,
    description TEXT NOT NULL,

    FOREIGN KEY (category_id)
        REFERENCES categories(id)
);

-- Table 3 : Applications
CREATE TABLE IF NOT EXISTS applications (
    id INTEGER PRIMARY KEY,
    algorithm_id INTEGER NOT NULL,
    domain TEXT NOT NULL,
    use_case TEXT NOT NULL,

    FOREIGN KEY (algorithm_id)
        REFERENCES algorithms(id)
);
