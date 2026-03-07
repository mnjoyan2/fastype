import { Injectable } from '@nestjs/common';
import { execFile } from 'child_process';
import { promisify } from 'util';
import { join } from 'path';

const execFileAsync = promisify(execFile);

export interface InferDto {
  prompt: string;
  tokens?: number;
  temperature?: number;
  top_k?: number;
  top_p?: number;
  model?: string;
}

@Injectable()
export class AppService {
  async infer(dto: InferDto): Promise<string> {
    const modelDir = join(__dirname, '..', '..');
    const payload = JSON.stringify(dto);
    const { stdout } = await execFileAsync(
      'python3',
      ['infer.py', payload],
      { cwd: modelDir, maxBuffer: 1024 * 1024 * 10 },
    );
    const lastLine = stdout.trim().split('\n').pop() ?? '{}';
    const result = JSON.parse(lastLine);
    return result.completion ?? '';
  }
}
