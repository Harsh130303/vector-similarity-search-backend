# Vector Similarity Search Backend Service

## Overview
This project implements a backend service for storing, managing,
and querying high-dimensional vectors using similarity search.

The system follows clean backend architecture principles and
is designed to be scalable, maintainable, and extensible.

## Architecture
The service is structured into multiple layers:

- Configuration Layer
- API Layer (FastAPI)
- Service Layer (Business Logic)
- Similarity Engine
- Persistence Layer (Repository Pattern)

## Features
- Vector storage with metadata
- Distance-based similarity search
- Configurable top-k retrieval
- Multiple distance metrics (Euclidean, Cosine)
- Input validation and error handling
- Service statistics and health endpoints

## Tech Stack
- Python
- FastAPI
- Pydantic
- NumPy
- SciPy


