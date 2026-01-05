//! LSM-VEC: Disk-based vector search with HNSW graph indexing on LSM-tree storage
//!
//! This crate implements the LSM-VEC algorithm as described in the paper:
//! "LSM-VEC: Large-scale Disk-based Vector Search via LSM-tree"
//!
//! Key features:
//! - HNSW (Hierarchical Navigable Small World) graph for fast approximate search
//! - LSM-tree storage for graph edges via SlateDB
//! - Separate contiguous vector file for O(1) vector access
//! - SimHash-based pruning for improved performance
//!
//! # Example
//!
//! ```no_run
//! use lsm_vec::{LsmVecConfig, LsmVecDb};
//! use slatedb::Db;
//! use std::sync::Arc;
//!
//! # async fn example() -> Result<(), Box<dyn std::error::Error>> {
//! // Create SlateDB instance
//! let db = Arc::new(Db::builder("test", object_store).build().await?);
//!
//! // Configure LSM-VEC
//! let config = LsmVecConfig::new(128) // 128-dimensional vectors
//!     .with_ef_construction(200)
//!     .with_ef_search(100);
//!
//! // Open LSM-VEC database
//! let vec_db = LsmVecDb::open(db, &vector_path, config).await?;
//!
//! // Insert vectors
//! let vector = vec![0.1, 0.2, 0.3]; // ... 128 dimensions
//! let id = vec_db.insert(vector).await?;
//!
//! // Search for similar vectors
//! let query = vec![0.15, 0.25, 0.35]; // ... 128 dimensions
//! let results = vec_db.search(&query, 10).await?;
//! # Ok(())
//! # }
//! ```

mod distance;
mod error;
mod graph_store;
mod index;
mod simhash;
mod types;
mod upper_graph;
mod vector_file;

use std::path::Path;
use std::sync::Arc;

use slatedb::Db;

use crate::graph_store::GraphStore;
use crate::index::HnswIndex;
use crate::vector_file::VectorFile;

// Re-export public types
pub use crate::error::{LsmVecError, Result};
pub use crate::types::{
    Dimension, DistanceMetric, LayerId, LsmVecConfig, NodeId, NodeMetadata, SearchResult,
};

/// LSM-VEC database
///
/// Main interface for vector indexing and search operations.
/// Combines HNSW graph indexing with LSM-tree storage for edges
/// and separate contiguous vector storage.
pub struct LsmVecDb {
    index: HnswIndex,
    #[allow(dead_code)]
    vectors: Arc<VectorFile>,
}

impl LsmVecDb {
    /// Open LSM-VEC database
    ///
    /// # Arguments
    /// - `db`: SlateDB instance for graph edges
    /// - `vector_path`: Path to vector file (separate from LSM)
    /// - `config`: Index configuration
    ///
    /// # Returns
    /// A new LSM-VEC database instance
    ///
    /// # Errors
    /// Returns error if:
    /// - Vector file cannot be opened or created
    /// - Configuration is invalid
    /// - Database initialization fails
    pub async fn open(db: Arc<Db>, vector_path: &Path, config: LsmVecConfig) -> Result<Self> {
        let vectors = Arc::new(VectorFile::open(vector_path, config.dimension)?);
        let graph_store = Arc::new(GraphStore::new(db));
        let index = HnswIndex::new(vectors.clone(), graph_store, config).await?;

        Ok(Self { index, vectors })
    }

    /// Insert a vector into the index
    ///
    /// # Arguments
    /// - `vector`: The vector to insert (must match configured dimension)
    ///
    /// # Returns
    /// The assigned node ID for the inserted vector
    ///
    /// # Errors
    /// Returns error if:
    /// - Vector dimension doesn't match configuration
    /// - Storage operation fails
    pub async fn insert(&self, vector: Vec<f32>) -> Result<NodeId> {
        self.index.insert(vector).await
    }

    /// Delete a vector by its ID
    ///
    /// # Arguments
    /// - `id`: The node ID to delete
    ///
    /// # Errors
    /// Returns error if:
    /// - Node doesn't exist
    /// - Storage operation fails
    pub async fn delete(&self, id: NodeId) -> Result<()> {
        self.index.delete(id).await
    }

    /// Perform k-nearest neighbor search
    ///
    /// # Arguments
    /// - `query`: Query vector (must match configured dimension)
    /// - `k`: Number of nearest neighbors to return
    ///
    /// # Returns
    /// Vector of search results sorted by distance (closest first)
    ///
    /// # Errors
    /// Returns error if:
    /// - Query dimension doesn't match configuration
    /// - Index is empty
    /// - Storage operation fails
    pub async fn search(&self, query: &[f32], k: usize) -> Result<Vec<SearchResult>> {
        self.index.search(query, k).await
    }

    /// Perform k-nearest neighbor search with custom ef parameter
    ///
    /// # Arguments
    /// - `query`: Query vector (must match configured dimension)
    /// - `k`: Number of nearest neighbors to return
    /// - `ef`: Search width parameter (higher = better recall, slower search)
    ///
    /// # Returns
    /// Vector of search results sorted by distance (closest first)
    ///
    /// # Errors
    /// Returns error if:
    /// - Query dimension doesn't match configuration
    /// - Index is empty
    /// - Storage operation fails
    pub async fn search_with_ef(
        &self,
        query: &[f32],
        k: usize,
        ef: usize,
    ) -> Result<Vec<SearchResult>> {
        self.index.search_with_ef(query, k, ef).await
    }

    /// Get a vector by its ID
    ///
    /// # Arguments
    /// - `id`: The node ID to retrieve
    ///
    /// # Returns
    /// The vector if it exists, None otherwise
    ///
    /// # Errors
    /// Returns error if storage operation fails
    pub fn get(&self, id: NodeId) -> Result<Option<Vec<f32>>> {
        self.index.get(id)
    }

    /// Get index statistics
    ///
    /// # Returns
    /// Statistics about the current index state
    pub fn stats(&self) -> crate::index::IndexStats {
        self.index.stats()
    }
}
