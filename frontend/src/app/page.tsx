import { Button } from "@/components/ui/button";
import Image from "next/image";
import AppResultsSection from "../components/AppResultsSection";
import AppTeamInfo from "@/components/AppTeamInfo";

export default function Home() {
  return (
    <div className="flex flex-col">
      {/* Two square divs */}
      <div className="flex gap-4 mb-10 w-full">
        <div className="bg-blue-200 rounded-lg flex-1 flex items-center">
          <AppResultsSection />
        </div>
        <div className="p-6 rounded-lg flex-1 flex items-center justify-center">
          <p className="text-lg font-semibold">
            <AppTeamInfo />
          </p>
        </div>
      </div>

      {/* Bottom flex row with 3 elements */}
      <div className="flex flex-row gap-4 w-full">
        <div className="bg-primary-foreground p-4 rounded-lg flex-1">
          <p className="flex items-center justify-center h-32">
            Graph 1 (team stats bar chart)
          </p>
        </div>
        <div className="bg-primary-foreground p-4 rounded-lg flex-1">
          <p className="flex items-center justify-center h-32">
            Graph 2 (championship% of top 10 teams pie chart)
          </p>
        </div>
        <div className="bg-primary-foreground p-4 rounded-lg flex-1">
          <p className="flex items-center justify-center h-32">
            Graph 3 (team per game stats radar chart)
          </p>
        </div>
      </div>

      <div className="flex flex-row w-full h-64 bg-blue-500 items-center justify-center mt-10 rounded-lg">
        hello
      </div>
    </div>
  );
}
