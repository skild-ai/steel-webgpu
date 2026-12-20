export interface SolveStageSpec {
  name: string;
  code: string;
  uses: string[];
  groups?: number;
  entryPoint?: string;
}
export declare function solveWGSL(C: Record<string, any>, hooks?: Record<string, any>): string;
export declare function solveSplitStages(C: Record<string, any>, hooks?: Record<string, any>): SolveStageSpec[];
