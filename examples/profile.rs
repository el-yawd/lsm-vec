use std::sync::Arc;

use lsm_vec::{LsmVecConfig, LsmVecDb};
use object_store::local::LocalFileSystem;
use rand::{Rng, rng};
use slatedb::Db;
use tempfile::tempdir;

#[tokio::main]
async fn main() {
    let mut rng = rng();

    for _ in 0..3 {
        // Run many iterations
        let (db, dir) = create_test_db().await;
        let vector_path = dir.path().join("vectors.bin");
        let config = LsmVecConfig::new(8);
        let vec_db = LsmVecDb::open(db, &vector_path, config).await.unwrap();

        for _ in 0..50 {
            let v: Vec<f32> = (0..8).map(|_| rng.random_range(-1.0..1.0)).collect();
            vec_db.insert(v).await.unwrap();
        }

        for _ in 0..20 {
            let query: Vec<f32> = (0..8).map(|_| rng.random_range(-1.0..1.0)).collect();
            let _results = vec_db.search(&query, 10).await.unwrap();
        }
    }
}

async fn create_test_db() -> (Arc<Db>, tempfile::TempDir) {
    let dir = tempdir().unwrap();
    let object_store: Arc<dyn object_store::ObjectStore> =
        Arc::new(LocalFileSystem::new_with_prefix(dir.path()).unwrap());
    let db = Db::builder("test", object_store).build().await.unwrap();
    (Arc::new(db), dir)
}
