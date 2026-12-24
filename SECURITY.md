# Security

## What it reads and keeps

- **Your provider's key**, from the environment variable that the settings name, or from the file `.env` in the state folder (`~/.model-mesh`). The server writes it nowhere. The file is plain text: set its mode to 600.
- **Results**, in `mesh.db` and `audit/` in the same folder: model names, times, sizes, status codes and counts. No questions and no answers.
- **A log** on the terminal, or in `mesh.log` when it runs as a service. When an answer does not pass the check, the log line holds up to 200 characters of the first message, 300 of the last one and 300 of the answer. After an error it holds up to 200 characters of the provider's text, which can repeat yours.

## What leaves your computer

Your requests, with your key, to the one provider in the settings. When a model fails, the same text goes to the next model of that provider. There is no telemetry and no update check.

## What it does not protect from

- **It has no login.** Any program on your computer can use the port, and so your key. It listens on `127.0.0.1` only. If you set `listen.host` to another address, everybody who reaches that address can use it.
- **Web pages.** A page in your browser can send requests to a port on your computer. The server refuses them when the `Origin` or `Host` header names another site, or when `Origin` is `null`. A page can still load a `GET` address as a picture, but it can not read it. With another `listen.host`, `Host` is not checked.
- **What a model says.** The server checks that an answer is there, not what is in it.

## Report a problem

Please use [Report a vulnerability](https://github.com/scubamount/model-mesh/security/advisories/new), not a public issue. The newest commit on `main` is the version that gets fixes.
