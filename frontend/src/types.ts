export type AnchorType = 'phosphonic' | 'carboxylic' | 'any'
export type SubstitutionMode = 'symmetric' | 'mono' | 'asymmetric'

export interface DesignBrief {
  perovskite_vbm: number
  dipole_min: number
  dipole_max: number
  logp_min: number
  logp_max: number
  anchor: AnchorType
  sa_max: number
}

export interface MetricStatus {
  homo: 'pass' | 'barrier_risk' | 'too_shallow' | 'missing'
  dipole: 'pass' | 'out_of_window' | 'missing'
  logP: 'pass' | 'too_hydrophobic' | 'too_hydrophilic' | 'missing'
  sa: 'pass' | 'hard' | 'missing'
  ood: boolean
  all_pass: boolean
}

export interface MoleculeItem {
  rank?: number
  name?: string
  core: string
  site?: string
  subs?: string
  substitution_mode?: SubstitutionMode
  HOMO_eV: number | null
  dipole_D: number | null
  logP: number | null
  SA: number | null
  sim_max?: number | null
  nearest_known?: string
  homo_ood?: boolean
  metric_source?: 'dft_B3LYP_def2SVP' | 'dft_B3LYP_def2TZVP' | 'surrogate_pred'
  dft_source?: string
  LUMO_eV?: number | null
  gap_eV?: number | null
  dft_method?: string
  wall_s?: number
  from_cache?: boolean
  status?: MetricStatus
  smiles: string
  image_url?: string | null
  n_devices?: number
  pce_median?: number | null
  pce_best?: number | null
  architecture?: string
  above_sq_limit?: boolean
  source?: string
}

export interface CoreBenchmark {
  core: string
  name_cn: string
  geometry_class?: string
  smiles: string
  source?: string
  dft_homo_eV: number | null
  dft_lumo_eV: number | null
  dft_gap_eV: number | null
  dft_dipole_D: number | null
  est_homo_eV?: number | null
  est_dipole_D?: number | null
  bare_sa?: number | null
  thumb_url?: string | null
}

export interface SynthItem {
  index: number
  core: string
  site?: string
  subs?: string[]
  SA: number | null
  sa_pass_2_5: boolean
  risk_flags: string[]
  retrosynthesis_hints?: string[]
  topology_graph?: string
  image_url?: string | null
  smiles: string
  error?: string
}

export interface MechanismMatch {
  rank: number
  id: string
  paper_id: string
  doi: string
  title: string
  entities: string[]
  claim_type: string
  claim_type_cn: string
  claim: string
  basis: string
  basis_cn: string
  system_context?: string
  quote?: string
  locator?: string
  rrf_score?: number
  candidate_only?: boolean
}

export interface ModelOption {
  id: string
  label: string
  provider: 'openai' | 'ollama'
  base_url: string
  tag: string
  configured: boolean
}

export interface ModelProfile {
  id: string
  label: string
  model: string
  provider: 'openai' | 'ollama'
  base_url: string
  api_key: string
  temperature: number
  builtin?: boolean
  configured?: boolean
}

export interface ToolEvent {
  id: string
  name: string
  args?: Record<string, unknown>
  status: 'running' | 'done' | 'error'
  progress?: string
  data?: Record<string, unknown>
}

export interface ChatMessage {
  id: string
  role: 'user' | 'assistant'
  content: string
  reasoning?: string
  tools?: ToolEvent[]
  createdAt: number
}

export interface ConversationThread {
  id: string
  title: string
  updatedAt: number
  messages: ChatMessage[]
  sessionId: string | null
  shortlist: MoleculeItem[]
}
