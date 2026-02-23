use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Query {
    pub id: usize,
    pub benchmark: String,
    pub scale: usize,
    pub random_seed: usize,
    pub query_id: usize,
    pub sql: String,
}

impl Query {
    pub fn query_name(&self) -> String {
        format!(
            "ID{}_{}_SF{}_Q{}_R{}",
            self.id, self.benchmark, self.scale, self.query_id, self.random_seed
        )
    }
}
