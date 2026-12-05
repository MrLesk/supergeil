import { mkdirSync } from 'node:fs';
import { dirname } from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import type { AuthUser } from './auth.ts';
import type { BodyProfile, Gender } from './bodyProfile.ts';

export interface UsersDb {
  /** The saved body details of one user, or null when the user has not saved any. */
  getProfile(userId: string): BodyProfile | null;
  /** Creates the user's row, or updates it when the user already has one. */
  saveProfile(user: AuthUser, profile: BodyProfile): void;
  close(): void;
}

/**
 * Opens the SQLite database and creates the users table when it is missing.
 * One row per user. The key is the Auth0 user id, so two users can never share a row.
 *
 * @param file Path of the database file, or ":memory:" for a database that lives only until the process ends.
 */
export function openUsersDb(file: string): UsersDb {
  if (file !== ':memory:') mkdirSync(dirname(file), { recursive: true });
  const database = new DatabaseSync(file);

  // STRICT makes SQLite refuse a value of the wrong type. The times are in UTC.
  database.exec(`
    CREATE TABLE IF NOT EXISTS users (
      auth0_user_id TEXT PRIMARY KEY,
      email TEXT,
      gender TEXT NOT NULL,
      height_cm INTEGER NOT NULL,
      weight_kg INTEGER NOT NULL,
      created_at TEXT NOT NULL DEFAULT (datetime('now')),
      updated_at TEXT NOT NULL DEFAULT (datetime('now'))
    ) STRICT
  `);

  // The "?" marks are filled in by SQLite itself. Never build SQL text from user input.
  const selectProfile = database.prepare('SELECT gender, height_cm, weight_kg FROM users WHERE auth0_user_id = ?');
  const saveProfile = database.prepare(`
    INSERT INTO users (auth0_user_id, email, gender, height_cm, weight_kg) VALUES (?, ?, ?, ?, ?)
    ON CONFLICT (auth0_user_id) DO UPDATE SET
      email = excluded.email,
      gender = excluded.gender,
      height_cm = excluded.height_cm,
      weight_kg = excluded.weight_kg,
      updated_at = datetime('now')
  `);

  return {
    getProfile(userId) {
      const row = selectProfile.get(userId);
      if (!row) return null;
      // Only saveProfile writes these columns, and it only gets data that parseBodyProfile has checked.
      return { gender: row.gender as Gender, heightCm: Number(row.height_cm), weightKg: Number(row.weight_kg) };
    },
    saveProfile(user, profile) {
      saveProfile.run(user.userId, user.email, profile.gender, profile.heightCm, profile.weightKg);
    },
    close() {
      database.close();
    },
  };
}
