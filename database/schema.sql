PRAGMA foreign_keys = ON;
CREATE TABLE IF NOT EXISTS categories (
    id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE, description TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS algorithms (
    id INTEGER PRIMARY KEY, category_id INTEGER NOT NULL,
    name TEXT NOT NULL UNIQUE, description TEXT NOT NULL,
    FOREIGN KEY (category_id) REFERENCES categories(id)
);
CREATE TABLE IF NOT EXISTS applications (
    id INTEGER PRIMARY KEY, algorithm_id INTEGER NOT NULL,
    domain TEXT NOT NULL, use_case TEXT NOT NULL,
    FOREIGN KEY (algorithm_id) REFERENCES algorithms(id)
);
