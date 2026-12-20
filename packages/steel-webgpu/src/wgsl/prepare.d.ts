export interface ComputeStageSpec {
  name: string;
  code: string;
  uses: string[];
  groups?: number;
  entryPoint?: string;
}
export declare function prepareWGSL(C: Record<string, any>): string;
export declare function prepareSplitStages(C: Record<string, any>): ComputeStageSpec[];
